import logging
import os
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from .utils import misc
from .utils.logging_config import get_logger, setup_logging

logger = get_logger(__name__)


def _to_container(value):
    if isinstance(value, DictConfig) or OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def mixed_precision_to_dtype(mixed_precision: str) -> torch.dtype:
    key = str(mixed_precision).strip().lower()
    dtypes = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if key not in dtypes:
        raise ValueError(f"Unsupported mixed_precision: {mixed_precision}. Expected one of {sorted(dtypes)}.")
    return dtypes[key]


def create_slap(
    *,
    model_id: str,
    tokenizer_model_id: str,
    video_expert_config,
    action_expert_config,
    tokenizer_max_len: int = 128,
    load_text_encoder: bool = True,
    redirect_common_files: bool = True,
    proprio_dim: int | None = None,
    action_expert_init_path: str | None = None,
    skip_pretrained_load: bool = False,
    readout_layer: int = 15,
    checkpoint_mixed_attn: bool = True,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    video_timestep_min: float | None = 0.999,
    camera_layout: str = "dual",
    num_video_frames: int = 9,
    semantic_supervision: bool = True,
    semantic_encoder=None,
    joint_video_denoising: bool | None = None,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Hydra entry point for building a SLAP model (see `configs/model/slap.yaml`)."""
    from .models.slap import SLAP

    loss = _to_container(loss) or {}
    return SLAP.from_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        redirect_common_files=bool(redirect_common_files),
        video_expert_config=_to_container(video_expert_config),
        action_expert_config=_to_container(action_expert_config),
        action_expert_init_path=action_expert_init_path,
        skip_pretrained_load=bool(skip_pretrained_load),
        readout_layer=int(readout_layer),
        proprio_dim=None if proprio_dim is None else int(proprio_dim),
        checkpoint_mixed_attn=bool(checkpoint_mixed_attn),
        video_scheduler=_to_container(video_scheduler),
        action_scheduler=_to_container(action_scheduler),
        lambda_rep=float(loss.get("lambda_rep", 1.0)),
        lambda_action=float(loss.get("lambda_action", 1.0)),
        lambda_video=float(loss.get("lambda_video", 0.0)),
        video_timestep_min=None if video_timestep_min is None else float(video_timestep_min),
        camera_layout=str(camera_layout),
        num_video_frames=int(num_video_frames),
        semantic_supervision=bool(semantic_supervision),
        semantic_encoder=_to_container(semantic_encoder),
        joint_video_denoising=joint_video_denoising,
    )


def build_datasets(data_cfg: DictConfig):
    train_ds = instantiate(data_cfg.train)
    if data_cfg.get("val") is None:
        return train_ds, train_ds
    stats_path = (
        data_cfg.val.get("pretrained_norm_stats")
        or data_cfg.train.get("pretrained_norm_stats")
        or os.path.join(misc.get_work_dir(), "dataset_stats.json")
    )
    logger.info("Building val dataset with pretrained_norm_stats: %s", stats_path)
    return train_ds, instantiate(data_cfg.val, pretrained_norm_stats=stats_path)


def _resolve_train_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return f"cuda:{local_rank if 0 <= local_rank < torch.cuda.device_count() else 0}"


def run_training(cfg: DictConfig):
    from .trainer import SLAPTrainer

    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    misc.register_work_dir(cfg.output_dir)
    with open(Path(cfg.output_dir) / "config.yaml", "w") as f:
        OmegaConf.save(OmegaConf.to_container(cfg, resolve=True), f)

    model = instantiate(cfg.model, model_dtype=mixed_precision_to_dtype(cfg.mixed_precision), device=_resolve_train_device())
    train_ds, val_ds = build_datasets(cfg.data)
    SLAPTrainer(cfg=cfg, model=model, train_dataset=train_ds, val_dataset=val_ds).train()
