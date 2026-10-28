"""Build the action-expert warm start from the pretrained Wan2.2 video DiT.

Every backbone tensor of the video expert (hidden 3072) is resized to the action
expert shape (hidden 1024) by sequential 1-D linear interpolation; tensors whose
last dimension shrinks are rescaled by alpha = sqrt(d_video / d_action) so that
activations keep their variance. `action_encoder.*` and `head.*` stay random.

    python scripts/init_action_expert.py --output checkpoints/action_expert_init_1024.pt
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from slap.models.action_expert import ActionExpert
from slap.models.wan.helpers.loader import load_wan22_ti2v_5b_components

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
# The action/text dims of the action expert do not matter here: `action_encoder` and `head` are skipped.
PLACEHOLDER_ACTION_DIM = 7


def _interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).to(torch.float32)
    flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return flat.reshape(*tensor.shape[:-1], new_size)


def resize_tensor(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """Resize `src` to `target_shape` one dimension at a time (same rank)."""
    out = src.to(torch.float32)
    if out.ndim != len(target_shape):
        raise ValueError(f"Rank mismatch: src={tuple(src.shape)} target={target_shape}")
    for dim, new_size in enumerate(target_shape):
        if out.shape[dim] == new_size:
            continue
        out = _interpolate_last_dim(out.movedim(dim, -1).contiguous(), new_size).movedim(-1, dim).contiguous()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-config", default="configs/model/slap.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    parser.add_argument("--no-alpha-scaling", action="store_true", help="Disable the sqrt(d_v / d_a) rescaling.")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.model_config)
    video_cfg = OmegaConf.to_container(cfg.video_expert_config, resolve=False)
    action_cfg = OmegaConf.to_container(cfg.action_expert_config, resolve=False)
    video_cfg["use_gradient_checkpointing"] = False
    action_cfg["use_gradient_checkpointing"] = False
    action_cfg["action_dim"] = PLACEHOLDER_ACTION_DIM
    dtype = DTYPES[args.dtype]

    video_expert = load_wan22_ti2v_5b_components(
        device=args.device,
        torch_dtype=dtype,
        model_id=cfg.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"),
        tokenizer_model_id=cfg.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B"),
        redirect_common_files=bool(cfg.get("redirect_common_files", True)),
        dit_config=video_cfg,
        load_text_encoder=False,
    ).dit
    action_expert = ActionExpert(**action_cfg).to(device=args.device, dtype=dtype)
    if len(action_expert.blocks) != len(video_expert.blocks):
        raise ValueError("Action and video experts must have the same number of layers.")
    if (action_expert.num_heads, action_expert.attn_head_dim) != (video_expert.num_heads, video_expert.attn_head_dim):
        raise ValueError("Action and video experts must share num_heads / attn_head_dim.")

    action_state = action_expert.state_dict()
    video_state = video_expert.state_dict()
    backbone = {}
    for key in sorted(ActionExpert.backbone_key_set(action_state.keys())):
        src, target = video_state[key], action_state[key]
        value = src
        if tuple(src.shape) != tuple(target.shape):
            value = resize_tensor(src, tuple(target.shape))
            if not args.no_alpha_scaling and src.ndim >= 2 and src.shape[-1] != target.shape[-1]:
                value = value * (src.shape[-1] / target.shape[-1]) ** 0.5
        backbone[key] = value.detach().to(dtype=target.dtype, device="cpu").contiguous()

    payload = {
        "policy": {
            "skip_prefixes": list(ActionExpert.BACKBONE_SKIP_PREFIXES),
            "alpha_scaling": not args.no_alpha_scaling,
            "interpolation": "sequential_1d_linear_align_corners_true",
        },
        "backbone_state_dict": backbone,
        "meta": {key: action_cfg[key] for key in ActionExpert.BACKBONE_META_KEYS},
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved action expert init ({len(backbone)} tensors) to {args.output}")


if __name__ == "__main__":
    main()
