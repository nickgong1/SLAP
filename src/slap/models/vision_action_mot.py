"""Vision-action mixture-of-transformers (MoT).

The video expert and the action expert keep separate weights (projections,
cross-attention, FFN, modulation) but share one joint self-attention per layer
("vision-action joint attention"). Both experts hold exactly `readout_layer + 1`
blocks: actions and semantic latents are read out from the last shared block.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from slap.utils.logging_config import get_logger

from .wan.wan_video_dit import flash_attention, modulate, rope_apply

logger = get_logger(__name__)

EXPERTS = ("video", "action")


class VisionActionMoT(nn.Module):
    def __init__(
        self,
        video_expert: nn.Module,
        action_expert: nn.Module,
        checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        # `mixtures` / expert keys are kept for compatibility with existing checkpoints.
        self.mixtures = nn.ModuleDict({"video": video_expert, "action": action_expert})
        self.checkpoint_mixed_attn = checkpoint_mixed_attn

        self.num_layers = len(video_expert.blocks)
        self.num_heads = video_expert.num_heads
        self.attn_head_dim = video_expert.attn_head_dim
        if len(action_expert.blocks) != self.num_layers:
            raise ValueError(
                f"Experts must have the same depth, got {self.num_layers} and {len(action_expert.blocks)}"
            )
        if action_expert.num_heads != self.num_heads or action_expert.attn_head_dim != self.attn_head_dim:
            raise ValueError("Experts must share `num_heads` and `attn_head_dim` for joint attention.")

        for name in EXPERTS:
            n_params = sum(p.numel() for p in self.mixtures[name].parameters()) / 1e9
            logger.info("MoT expert '%s': %d layers, %.2fB params", name, self.num_layers, n_params)

    # ------------------------------------------------------------------
    # Per-block building blocks
    # ------------------------------------------------------------------

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = t_mod.ndim == 4
        mods = (block.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=2 if has_seq else 1)
        if has_seq:
            mods = tuple(m.squeeze(2) for m in mods)
        return mods  # shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(device=q.device)

        def _fn(q_, k_, v_):
            return flash_attention(q=q_, k=k_, v=v_, num_heads=self.num_heads, ctx_mask=mask)

        if self.checkpoint_mixed_attn and self.training:
            return checkpoint(_fn, q, k, v, use_reentrant=False)
        return _fn(q, k, v)

    def _qkv(self, block, x: torch.Tensor, freqs: torch.Tensor, t_mod: torch.Tensor):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        h = modulate(block.norm1(x), shift_msa, scale_msa)
        attn = block.self_attn
        q = rope_apply(attn.norm_q(attn.q(h)), freqs, block.num_heads)
        k = rope_apply(attn.norm_k(attn.k(h)), freqs, block.num_heads)
        v = attn.v(h)
        post_state = (x, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        return q, k, v, post_state

    @staticmethod
    def _post_block(block, attn_out, x, gate_msa, shift_mlp, scale_mlp, gate_mlp, context, context_mask):
        x = x + gate_msa * block.self_attn.o(attn_out)
        if context_mask is not None and context_mask.dim() == 3:
            context_mask = context_mask.unsqueeze(1)
        x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
        x = x + gate_mlp * block.ffn(modulate(block.norm2(x), shift_mlp, scale_mlp))
        return x

    def _post(self, expert, block, attn_out, post_state, context: dict) -> torch.Tensor:
        """Self-attn residual, expert-specific cross-attention and FFN (optionally checkpointed)."""

        def _fn(attn_out_, x_, gate_msa_, shift_mlp_, scale_mlp_, gate_mlp_):
            return self._post_block(
                block, attn_out_, x_, gate_msa_, shift_mlp_, scale_mlp_, gate_mlp_,
                context["context"], context["mask"],
            )

        if getattr(expert, "use_gradient_checkpointing", False) and self.training:
            return checkpoint(_fn, attn_out, *post_state, use_reentrant=False)
        return _fn(attn_out, *post_state)

    # ------------------------------------------------------------------
    # Joint forward (training / joint denoising)
    # ------------------------------------------------------------------

    def forward(
        self,
        tokens: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs: Dict[str, torch.Tensor],
        context: Dict[str, dict],
        t_mod: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Run all shared layers on [video ; action] tokens.

        Args:
            tokens: per-expert input tokens `[B, S_e, D_e]`.
            attention_mask: boolean joint mask `[S_v + S_a, S_v + S_a]`.
            freqs: per-expert RoPE frequencies `[S_e, 1, rope_dim]`.
            context: per-expert `{"context": [B, L, D_e], "mask": [B, S_e, L]}` for cross-attention.
            t_mod: per-expert time modulation.
        Returns:
            Per-expert output tokens of the readout (last) layer.
        """
        total = sum(tokens[name].shape[1] for name in EXPERTS)
        if attention_mask.shape != (total, total):
            raise ValueError(f"`attention_mask` must be [{total}, {total}], got {tuple(attention_mask.shape)}")

        tokens = dict(tokens)
        for layer_idx in range(self.num_layers):
            qs, ks, vs, post_states, seq_lens = [], [], [], {}, []
            for name in EXPERTS:
                block = self.mixtures[name].blocks[layer_idx]
                q, k, v, post_states[name] = self._qkv(block, tokens[name], freqs[name], t_mod[name])
                qs.append(q)
                ks.append(k)
                vs.append(v)
                seq_lens.append(tokens[name].shape[1])

            mixed = self._attention(torch.cat(qs, dim=1), torch.cat(ks, dim=1), torch.cat(vs, dim=1), attention_mask)

            start = 0
            for name, seq_len in zip(EXPERTS, seq_lens):
                expert = self.mixtures[name]
                tokens[name] = self._post(
                    expert, expert.blocks[layer_idx], mixed[:, start:start + seq_len], post_states[name], context[name]
                )
                start += seq_len
        return tokens

    # ------------------------------------------------------------------
    # Cached inference: video once, actions for every denoising step
    # ------------------------------------------------------------------

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context: dict,
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Run the video expert once and cache per-layer K/V.

        Video tokens never attend to action tokens, so their K/V are independent of
        the action denoising state and can be reused across all action steps.
        """
        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache = []
        for block in expert.blocks:
            q, k, v, post_state = self._qkv(block, x, video_freqs, video_t_mod)
            x = self._post(expert, block, self._attention(q, k, v, video_attention_mask), post_state, video_context)
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context: dict,
        video_kv_cache: list[dict[str, torch.Tensor]],
        action_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the action expert attending to cached video K/V.

        Args:
            action_attention_mask: action-query rows of the joint mask, `[S_a, S_v + S_a]`.
        """
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(f"`video_kv_cache` must have {self.num_layers} layers, got {len(video_kv_cache)}")
        expert = self.mixtures["action"]
        x = action_tokens
        for block, cache in zip(expert.blocks, video_kv_cache):
            q, k, v, post_state = self._qkv(block, x, action_freqs, action_t_mod)
            attn = self._attention(
                q, torch.cat([cache["k"], k], dim=1), torch.cat([cache["v"], v], dim=1), action_attention_mask
            )
            x = self._post(expert, block, attn, post_state, action_context)
        return x
