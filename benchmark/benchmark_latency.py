"""SLAP inference latency benchmark (random weights, no checkpoint needed).

Times the two stages of cached SLAP inference for one action chunk:
  video_prefill  : one pass of the video expert over the (noised) 9-frame latent, layers [0, K],
                   caching per-layer K/V
  action_denoise : N action denoising steps through the action expert, layers [0, K],
                   attending to the cached video K/V
VAE encoding of the first frame and T5 text encoding (cached per episode) are not included.

    python benchmark/benchmark_latency.py --readout-layers 15 29 --device cuda:0
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from slap.models.action_expert import ActionExpert  # noqa: E402
from slap.models.vision_action_mot import VisionActionMoT  # noqa: E402
from slap.models.wan.wan_video_dit import WanVideoDiT  # noqa: E402

VAE_TEMPORAL_DS = 4
VAE_SPATIAL_DS = 16
TEXT_LEN = 128


def _expert_configs(action_dim: int) -> tuple[dict, dict]:
    cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "model" / "slap.yaml")
    video = OmegaConf.to_container(cfg.video_expert_config, resolve=False)
    action = OmegaConf.to_container(cfg.action_expert_config, resolve=False)
    video.update(patch_size=tuple(video["patch_size"]), use_gradient_checkpointing=False)
    action.update(action_dim=action_dim, use_gradient_checkpointing=False)
    return video, action


def build_mot(readout_layer: int, action_dim: int, device, dtype) -> VisionActionMoT:
    video_cfg, action_cfg = _expert_configs(action_dim)
    video_expert, action_expert = WanVideoDiT(**video_cfg), ActionExpert(**action_cfg)
    for expert in (video_expert, action_expert):
        expert.blocks = expert.blocks[: readout_layer + 1]
    return VisionActionMoT(video_expert, action_expert, checkpoint_mixed_attn=False).to(device, dtype).eval()


def _sync(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def run_chunk(mot: VisionActionMoT, args, device, dtype) -> dict[str, float]:
    video_expert, action_expert = mot.mixtures["video"], mot.mixtures["action"]
    latent_t = (args.num_video_frames - 1) // VAE_TEMPORAL_DS + 1
    latents = torch.randn(1, video_expert.in_dim, latent_t, args.height // VAE_SPATIAL_DS,
                          args.width // VAE_SPATIAL_DS, device=device, dtype=dtype)
    context = torch.randn(1, TEXT_LEN, 4096, device=device, dtype=dtype)
    context_mask = torch.ones(1, TEXT_LEN, dtype=torch.bool, device=device)

    t0 = _sync(device)
    video_pre = video_expert.pre_dit(latents, torch.tensor([999.0], device=device, dtype=dtype), context, context_mask)
    video_len = video_pre["tokens"].shape[1]
    tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
    mask = torch.ones(video_len + args.action_horizon, video_len + args.action_horizon, dtype=torch.bool, device=device)
    mask[:video_len, :video_len] = video_expert.build_video_to_video_mask(video_len, tokens_per_frame, device)
    mask[:video_len, video_len:] = False
    kv_cache = mot.prefill_video_cache(
        video_pre["tokens"], video_pre["freqs"], video_pre["t_mod"],
        {"context": video_pre["context"], "mask": video_pre["context_mask"]}, mask[:video_len, :video_len],
    )
    t1 = _sync(device)

    action = torch.randn(1, args.action_horizon, action_expert.action_dim, device=device, dtype=dtype)
    for step in range(args.num_inference_steps):
        sigma = 1.0 - step / args.num_inference_steps
        action_pre = action_expert.pre_dit(action, torch.tensor([sigma * 1000.0], device=device, dtype=dtype),
                                           context, context_mask)
        out = mot.forward_action_with_video_cache(
            action_pre["tokens"], action_pre["freqs"], action_pre["t_mod"],
            {"context": action_pre["context"], "mask": action_pre["context_mask"]}, kv_cache, mask[video_len:],
        )
        action = action - action_expert.post_dit(out, action_pre) / args.num_inference_steps
    t2 = _sync(device)
    return {"video_prefill": (t1 - t0) * 1e3, "action_denoise": (t2 - t1) * 1e3, "total": (t2 - t0) * 1e3}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readout-layers", type=int, nargs="+", default=[15], help="Readout layer(s) K to benchmark")
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--num-video-frames", type=int, default=9)
    p.add_argument("--action-horizon", type=int, default=32)
    p.add_argument("--action-dim", type=int, default=7)
    p.add_argument("--height", type=int, default=224)
    p.add_argument("--width", type=int, default=448, help="Width of the composited multi-camera frame")
    p.add_argument("--num-warmup", type=int, default=3)
    p.add_argument("--num-measure", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    device, dtype = torch.device(args.device), torch.bfloat16
    for k in args.readout_layers:
        mot = build_mot(k, args.action_dim, device, dtype)
        print(f"\nReadout layer K={k} ({k + 1} layers per expert), {args.num_inference_steps} action steps, "
              f"{args.num_video_frames} frames at {args.height}x{args.width}")
        records = []
        for i in range(args.num_warmup + args.num_measure):
            result = run_chunk(mot, args, device, dtype)
            if i >= args.num_warmup:
                records.append(result)
        print(f"{'stage':<16}{'mean ms':>10}{'std ms':>10}{'min ms':>10}{'max ms':>10}")
        for stage in ("video_prefill", "action_denoise", "total"):
            vals = [r[stage] for r in records]
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            print(f"{stage:<16}{statistics.mean(vals):>10.1f}{std:>10.1f}{min(vals):>10.1f}{max(vals):>10.1f}")
        del mot
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
