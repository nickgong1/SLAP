"""Semantic latent supervision (L_REP).

Video-expert features at the readout layer are decoded by a lightweight decoder
(trained from scratch) into the feature space of a frozen semantic encoder
(DINOv3 / SigLIP2 / V-JEPA2) and aligned with cosine similarity.
Each camera view has its own decoder; the frozen encoder is shared.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from slap.utils.logging_config import get_logger

logger = get_logger(__name__)


# ----------------------------------------------------------------------
# Camera layouts: how multiple cameras are composited into one video frame
# ----------------------------------------------------------------------

CAMERA_LAYOUTS: Dict[str, List[str]] = {
    "single": ["main"],
    # Two cameras concatenated along width: [agent | wrist] (LIBERO, UR5e).
    "dual": ["agent", "wrist"],
    # RoboTwin composite: cam_high on the top 2/3, two wrist cameras side by side below.
    "robotwin": ["cam_high", "cam_left_wrist", "cam_right_wrist"],
}


def split_camera_views(
    layout: str,
    features: torch.Tensor,
    grid: Tuple[int, int, int],
    video: torch.Tensor,
) -> Dict[str, Tuple[torch.Tensor, Tuple[int, int, int], torch.Tensor]]:
    """Split composite DiT tokens and pixels into per-camera views.

    Args:
        features: `[B, f*h*w, D]` video-expert tokens.
        grid: `(f, h, w)` token grid.
        video: `[B, C, T, H, W]` pixels in [-1, 1].
    Returns:
        `{view: (tokens [B, N_view, D], grid_view, frames [B, T, C, H_view, W_view])}`.
    """
    f, h, w = grid
    B, _, D = features.shape
    feat = features.reshape(B, f, h, w, D)
    frames = video.permute(0, 2, 1, 3, 4)
    H, W = frames.shape[-2:]

    if layout == "single":
        regions = {"main": ((0, h), (0, w), (0, H), (0, W))}
    elif layout == "dual":
        regions = {
            "agent": ((0, h), (0, w // 2), (0, H), (0, W // 2)),
            "wrist": ((0, h), (w // 2, w), (0, H), (W // 2, W)),
        }
    elif layout == "robotwin":
        h_top, w_half, H_top, W_half = h * 2 // 3, w // 2, H * 2 // 3, W // 2
        regions = {
            "cam_high": ((0, h_top), (0, w), (0, H_top), (0, W)),
            "cam_left_wrist": ((h_top, h), (0, w_half), (H_top, H), (0, W_half)),
            "cam_right_wrist": ((h_top, h), (w_half, w), (H_top, H), (W_half, W)),
        }
    else:
        raise ValueError(f"Unknown camera_layout={layout!r}; expected one of {sorted(CAMERA_LAYOUTS)}")

    views = {}
    for name, ((h0, h1), (w0, w1), (y0, y1), (x0, x1)) in regions.items():
        view_feat = feat[:, :, h0:h1, w0:w1, :]
        views[name] = (
            view_feat.reshape(B, -1, D),
            (f, h1 - h0, w1 - w0),
            frames[:, :, :, y0:y1, x0:x1],
        )
    return views


# ----------------------------------------------------------------------
# Frozen semantic encoders (targets)
# ----------------------------------------------------------------------


class _FrozenImageEncoder(nn.Module):
    """Base class: per-frame encoder returning dense patch tokens."""

    temporal_stride: int = 1

    def _preprocess(self, frames: torch.Tensor) -> torch.Tensor:
        x = ((frames + 1.0) * 0.5).clamp(0, 1)
        x = F.interpolate(x, size=(self.input_resolution,) * 2, mode="bilinear", align_corners=False)
        return (x - self.mean.to(device=x.device, dtype=x.dtype)) / self.std.to(device=x.device, dtype=x.dtype)

    def _register_norm(self, mean, std):
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)


class DINOv3Encoder(_FrozenImageEncoder):
    def __init__(self, model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m", input_resolution: int = 224):
        super().__init__()
        from transformers import AutoModel

        self.input_resolution = input_resolution
        self.model = AutoModel.from_pretrained(model_name)
        cfg = self.model.config
        self.output_dim = int(cfg.hidden_size)
        self.patch_size = int(cfg.patch_size)
        self.num_prefix_tokens = 1 + int(getattr(cfg, "num_register_tokens", 4))
        self.spatial_size = input_resolution // self.patch_size
        self._register_norm([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """video: `[B, T, C, H, W]` in [-1, 1] -> (`[B, T, S, D]`, (H_p, W_p))."""
        B, T = video.shape[:2]
        x = self._preprocess(video.reshape(B * T, *video.shape[2:]))
        hidden = self.model(pixel_values=x).last_hidden_state[:, self.num_prefix_tokens:, :]
        return hidden.reshape(B, T, -1, hidden.shape[-1]), (self.spatial_size, self.spatial_size)


class SigLIP2Encoder(_FrozenImageEncoder):
    """SigLIP2 vision tower; dense `last_hidden_state` tokens (no CLS prefix)."""

    def __init__(self, model_name: str = "google/siglip2-large-patch16-256", input_resolution: int = 256):
        super().__init__()
        from transformers import AutoModel, AutoProcessor

        self.input_resolution = input_resolution
        processor = AutoProcessor.from_pretrained(model_name)
        full = AutoModel.from_pretrained(model_name)
        self.model = full.vision_model
        del full
        cfg = self.model.config
        self.output_dim = int(cfg.hidden_size)
        patch = cfg.patch_size
        self.patch_size = int(patch[0] if isinstance(patch, (list, tuple)) else patch)
        self.spatial_size = input_resolution // self.patch_size
        image_processor = getattr(processor, "image_processor", processor)
        self._register_norm(
            getattr(image_processor, "image_mean", None) or [0.5, 0.5, 0.5],
            getattr(image_processor, "image_std", None) or [0.5, 0.5, 0.5],
        )

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        B, T = video.shape[:2]
        x = self._preprocess(video.reshape(B * T, *video.shape[2:]))
        hidden = self.model(pixel_values=x).last_hidden_state
        return hidden.reshape(B, T, -1, hidden.shape[-1]), (self.spatial_size, self.spatial_size)


class VJEPA2Encoder(_FrozenImageEncoder):
    """V-JEPA2 video encoder; one token grid per `tubelet_size` frames."""

    def __init__(self, model_name: str = "facebook/vjepa2-vitl-fpc64-256", input_resolution: int = 256):
        super().__init__()
        from transformers import AutoModel, AutoVideoProcessor

        self.input_resolution = input_resolution
        processor = AutoVideoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        cfg = self.model.config
        self.output_dim = int(cfg.hidden_size)
        patch = cfg.patch_size
        self.patch_size = int(patch[0] if isinstance(patch, (list, tuple)) else patch)
        self.temporal_stride = int(cfg.tubelet_size)
        self.spatial_size = input_resolution // self.patch_size
        self._register_norm(
            getattr(processor, "image_mean", None) or [0.485, 0.456, 0.406],
            getattr(processor, "image_std", None) or [0.229, 0.224, 0.225],
        )

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        B, T = video.shape[:2]
        pad = (-T) % self.temporal_stride
        if pad:
            video = torch.cat([video, video[:, -1:].expand(-1, pad, -1, -1, -1)], dim=1)
            T += pad
        x = self._preprocess(video.reshape(B * T, *video.shape[2:]))
        # `get_vision_features` expects [B, T, C, H, W] and permutes internally.
        x = x.reshape(B, T, 3, self.input_resolution, self.input_resolution)
        features = self.model.get_vision_features(x)
        return features.reshape(B, T // self.temporal_stride, -1, features.shape[-1]), (
            self.spatial_size,
            self.spatial_size,
        )


SEMANTIC_ENCODERS = {
    "dinov3": (DINOv3Encoder, "facebook/dinov3-vitl16-pretrain-lvd1689m", 224),
    "siglip2": (SigLIP2Encoder, "google/siglip2-large-patch16-256", 256),
    "vjepa2": (VJEPA2Encoder, "facebook/vjepa2-vitl-fpc64-256", 256),
}


def build_semantic_encoder(name: str, model_name: str | None = None, input_resolution: int | None = None) -> nn.Module:
    if name not in SEMANTIC_ENCODERS:
        raise ValueError(f"Unknown semantic encoder {name!r}; expected one of {sorted(SEMANTIC_ENCODERS)}")
    cls, default_model, default_res = SEMANTIC_ENCODERS[name]
    encoder = cls(model_name=model_name or default_model, input_resolution=int(input_resolution or default_res))
    encoder.eval()
    encoder.requires_grad_(False)
    return encoder


# ----------------------------------------------------------------------
# Decoder
# ----------------------------------------------------------------------


class TemporalUpsample(nn.Module):
    """Depthwise transposed conv mapping `T_latent` DiT frames to `T_target` encoder frames."""

    def __init__(self, t_latent: int, t_target: int, dim: int):
        super().__init__()
        self.t_latent = t_latent
        self.t_target = t_target
        stride = math.ceil(t_target / t_latent)
        self.conv_t = nn.ConvTranspose1d(dim, dim, kernel_size=stride, stride=stride, groups=dim, bias=False)
        nn.init.ones_(self.conv_t.weight)
        self.conv_t.weight.data /= stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, T_latent, H, W, D]` -> `[B, T_target, H, W, D]`."""
        B, T, H, W, D = x.shape
        orig_dtype = x.dtype
        x = x.permute(0, 2, 3, 4, 1).reshape(B * H * W, D, T)
        x = self.conv_t(x.to(self.conv_t.weight.dtype)).to(orig_dtype)[:, :, : self.t_target]
        return x.reshape(B, H, W, D, self.t_target).permute(0, 4, 1, 2, 3)


class SemanticLatentDecoder(nn.Module):
    """Per-view MLP + temporal upsampler + bilinear spatial resize into the encoder token grid."""

    def __init__(
        self,
        view_names: List[str],
        dit_dim: int,
        hidden_dim: int,
        target_dim: int,
        num_latent_frames: int,
        num_target_frames: int,
    ):
        super().__init__()
        self.view_names = list(view_names)
        self.heads = nn.ModuleDict(
            {
                v: nn.Sequential(nn.Linear(dit_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, target_dim))
                for v in self.view_names
            }
        )
        self.temporal_upsamplers = nn.ModuleDict(
            {v: TemporalUpsample(num_latent_frames, num_target_frames, target_dim) for v in self.view_names}
        )

    def forward(
        self,
        view: str,
        tokens: torch.Tensor,
        grid: Tuple[int, int, int],
        target_spatial: Tuple[int, int],
    ) -> torch.Tensor:
        """`[B, f*h*w, D_dit]` -> `[B, T_target, H_t*W_t, D_target]` (float32)."""
        f, h, w = grid
        B = tokens.shape[0]
        x = self.heads[view](tokens)
        x = x.reshape(B, f, h, w, x.shape[-1]).float()
        x = self.temporal_upsamplers[view](x)
        T, D = x.shape[1], x.shape[-1]
        H_t, W_t = target_spatial
        if (h, w) != (H_t, W_t):
            x = x.reshape(B * T, h, w, D).permute(0, 3, 1, 2)
            x = F.interpolate(x, size=(H_t, W_t), mode="bilinear", align_corners=False)
            x = x.permute(0, 2, 3, 1)
        return x.reshape(B, T, H_t * W_t, D)


def semantic_alignment_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L_REP = 1 - mean cosine similarity over frames and tokens."""
    target = target[:, : pred.shape[1]].float()
    cos = (F.normalize(pred, dim=-1) * F.normalize(target, dim=-1)).sum(dim=-1)
    return 1.0 - cos.mean()


def convert_legacy_decoder_state(payload: dict, camera_layout: str) -> dict | None:
    """Map REPA-module weights from pre-SLAP checkpoints onto `SemanticLatentDecoder` keys."""
    state = {}
    if "repa_multi_module" in payload:
        for key, value in payload["repa_multi_module"].items():
            parts = key.split(".")
            # proj_heads.<view>.0.<i>.<p>  /  temporal_ups.<view>.0.conv_t.weight
            if parts[0] == "proj_heads" and parts[2] == "0":
                state[".".join(["heads", parts[1], *parts[3:]])] = value
            elif parts[0] == "temporal_ups" and parts[2] == "0":
                state[".".join(["temporal_upsamplers", parts[1], *parts[3:]])] = value
        return state
    if "repa_module" in payload:
        view_map = {"agent": "main"} if camera_layout == "single" else {"agent": "agent", "gripper": "wrist"}
        for key, value in payload["repa_module"].items():
            parts = key.split(".")
            # <agent|gripper>_proj_heads.0.<i>.<p>  /  <agent|gripper>_temporal_ups.0.conv_t.weight
            prefix, _, kind = parts[0].partition("_")
            if prefix not in view_map or parts[1] != "0":
                continue
            if kind == "proj_heads":
                state[".".join(["heads", view_map[prefix], *parts[2:]])] = value
            elif kind == "temporal_ups":
                state[".".join(["temporal_upsamplers", view_map[prefix], *parts[2:]])] = value
        return state
    return None
