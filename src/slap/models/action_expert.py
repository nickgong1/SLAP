"""Action expert of the SLAP mixture-of-transformers.

A compact DiT (hidden 1024) whose blocks mirror the video expert so that the two
experts can share joint self-attention layer by layer.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from slap.utils.logging_config import get_logger

from .wan.wan_video_dit import DiTBlock, precompute_freqs_cis, sinusoidal_embedding_1d

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ActionExpert(nn.Module):
    # Keys excluded from the warm-start payload (randomly initialized, action-specific).
    BACKBONE_SKIP_PREFIXES = ("action_encoder.", "head.")
    BACKBONE_META_KEYS = (
        "hidden_dim",
        "ffn_dim",
        "num_layers",
        "num_heads",
        "attn_head_dim",
        "text_dim",
        "freq_dim",
        "eps",
    )

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if attn_head_dim <= 0 or attn_head_dim % 2 != 0:
            raise ValueError(f"`attn_head_dim` must be positive and even for RoPE, got {attn_head_dim}")
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(hidden_dim=hidden_dim, attn_head_dim=attn_head_dim, num_heads=num_heads, ffn_dim=ffn_dim, eps=eps)
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        return {k for k in keys if not any(k.startswith(p) for p in cls.BACKBONE_SKIP_PREFIXES)}

    @classmethod
    def from_pretrained(
        cls,
        config: dict[str, Any],
        init_path: Optional[str] = None,
        skip_pretrained_load: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "ActionExpert":
        """Build the action expert, optionally warm-started from the interpolated video DiT.

        `init_path` is produced by `scripts/init_action_expert.py`.
        """
        expert = cls(**config).to(device=device, dtype=torch_dtype)
        if skip_pretrained_load:
            logger.info("Skipping action-expert warm start; weights are expected from a SLAP checkpoint.")
            return expert
        if not init_path:
            logger.info("No `action_expert_init_path`; action expert is randomly initialized.")
            return expert

        path = Path(init_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Action expert init checkpoint not found: {path}")

        payload = torch.load(str(path), map_location="cpu")
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise ValueError(f"`meta` missing in {path}")
        for key in cls.BACKBONE_META_KEYS:
            if key not in meta:
                raise ValueError(f"`meta.{key}` missing in {path}")
            expected, got = config[key], meta[key]
            mismatch = abs(float(got) - float(expected)) > 1e-12 if key == "eps" else int(got) != int(expected)
            if mismatch:
                raise ValueError(f"`meta.{key}` mismatch in {path}: expected {expected}, got {got}")

        backbone = payload.get("backbone_state_dict")
        if not isinstance(backbone, dict):
            raise ValueError(f"`backbone_state_dict` must be a dict in {path}")

        state = expert.state_dict()
        expected_keys = cls.backbone_key_set(state.keys())
        missing = sorted(expected_keys - set(backbone.keys()))
        unexpected = sorted(set(backbone.keys()) - expected_keys)
        if missing or unexpected:
            raise ValueError(
                f"Action expert init key mismatch in {path}: missing={missing[:10]}, unexpected={unexpected[:10]}"
            )
        for key in expected_keys:
            value, target = backbone[key], state[key]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(f"Shape mismatch for `{key}`: expected {tuple(target.shape)}, got {tuple(value.shape)}")
            state[key] = value.to(device=target.device, dtype=target.dtype)
        expert.load_state_dict(state, strict=True)
        logger.info("Warm-started action expert from %s (%d tensors).", path, len(expected_keys))
        return expert

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if action_tokens.ndim != 3 or action_tokens.shape[2] != self.action_dim:
            raise ValueError(
                f"`action_tokens` must be [B, T, {self.action_dim}], got shape {tuple(action_tokens.shape)}"
            )
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}")
        batch_size, seq_len = action_tokens.shape[:2]
        if context.shape[0] != batch_size:
            raise ValueError(f"Batch mismatch between action tokens and context: {batch_size} vs {context.shape[0]}")
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if context_mask is None:
            context_mask = torch.ones((batch_size, context.shape[1]), dtype=torch.bool, device=context.device)
        if seq_len > self.freqs.shape[0]:
            raise ValueError(f"Action horizon {seq_len} exceeds RoPE cache {self.freqs.shape[0]}.")

        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))
        return {
            "tokens": self.action_encoder(action_tokens),
            "freqs": self.freqs[:seq_len].view(seq_len, 1, -1).to(action_tokens.device),
            "t": t,
            "t_mod": t_mod,
            "context": self.text_embedding(context),
            "context_mask": context_mask.unsqueeze(1).expand(-1, seq_len, -1),
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        return self.head(tokens)
