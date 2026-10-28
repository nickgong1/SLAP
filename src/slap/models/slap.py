"""SLAP: Semantic Latent Action Prediction.

A world-action model built on Wan2.2-TI2V-5B as a vision-action
mixture-of-transformers. Instead of reconstructing future pixels/latents, the
video expert predicts future *semantic latents* (L_REP) from nearly-pure-noise
future video tokens, and the action expert reads out actions from the same
intermediate layer K through joint attention (L_Action). Layers after K are
discarded, and at inference the video branch is run once (KV cache) while only
the action tokens are iteratively denoised.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from slap.utils.logging_config import get_logger

from .action_expert import ActionExpert
from .semantic_decoder import (
    CAMERA_LAYOUTS,
    SemanticLatentDecoder,
    build_semantic_encoder,
    convert_legacy_decoder_state,
    semantic_alignment_loss,
    split_camera_views,
)
from .vision_action_mot import VisionActionMoT
from .wan.helpers.loader import load_wan22_ti2v_5b_components
from .wan.schedulers.flow_matching import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)

CHECKPOINT_FORMAT = "slap-v1"
LEGACY_ENCODER_NAMES = {"dino": "dinov3"}
_BLOCK_KEY = re.compile(r"^mixtures\.(video|action)\.blocks\.(\d+)\.")


class SLAP(nn.Module):
    def __init__(
        self,
        video_expert: nn.Module,
        action_expert: ActionExpert,
        vae: nn.Module,
        text_encoder: Optional[nn.Module] = None,
        tokenizer=None,
        *,
        text_dim: int,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        readout_layer: int = 15,
        checkpoint_mixed_attn: bool = True,
        video_scheduler: Optional[dict] = None,
        action_scheduler: Optional[dict] = None,
        lambda_rep: float = 1.0,
        lambda_action: float = 1.0,
        lambda_video: float = 0.0,
        video_timestep_min: Optional[float] = 0.999,
        camera_layout: str = "dual",
        num_video_frames: int = 9,
        semantic_supervision: bool = True,
        semantic_encoder: Optional[dict] = None,
        joint_video_denoising: Optional[bool] = None,
    ):
        super().__init__()
        if camera_layout not in CAMERA_LAYOUTS:
            raise ValueError(f"Unknown camera_layout={camera_layout!r}; expected one of {sorted(CAMERA_LAYOUTS)}")

        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = VisionActionMoT(video_expert, action_expert, checkpoint_mixed_attn=checkpoint_mixed_attn)
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.readout_layer = int(readout_layer)

        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        # The proprio state is appended as one extra token to the text context.
        self.proprio_encoder = (
            nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype) if self.proprio_dim is not None else None
        )

        video_scheduler = video_scheduler or {}
        action_scheduler = action_scheduler or {}
        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
            shift=float(video_scheduler.get("train_shift", 5.0)),
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
            shift=float(video_scheduler.get("infer_shift", 5.0)),
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(action_scheduler.get("num_train_timesteps", 1000)),
            shift=float(action_scheduler.get("train_shift", 5.0)),
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(action_scheduler.get("num_train_timesteps", 1000)),
            shift=float(action_scheduler.get("infer_shift", 5.0)),
        )

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.lambda_rep = float(lambda_rep)
        self.lambda_action = float(lambda_action)
        self.lambda_video = float(lambda_video)
        self.video_timestep_min = None if video_timestep_min is None else float(video_timestep_min)
        self.camera_layout = camera_layout
        self.num_video_frames = int(num_video_frames)
        # Default: iterative joint video+action denoising only for the video-flow-matching ablation.
        self.joint_video_denoising = (self.lambda_video > 0) if joint_video_denoising is None else bool(joint_video_denoising)

        self.semantic_encoder = None
        self.semantic_decoder = None
        self.semantic_encoder_name = None
        self.skip_first_frame = False
        if semantic_supervision and self.lambda_rep > 0:
            self._init_semantic_supervision(**(semantic_encoder or {}))

        self.to(self.device)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _init_semantic_supervision(
        self,
        name: str = "dinov3",
        model_name: Optional[str] = None,
        input_resolution: Optional[int] = None,
        decoder_hidden_dim: int = 1024,
        skip_first_frame: bool = False,
    ):
        self.semantic_encoder_name = name
        # Exclude the clean conditioning frame from supervision (used for the V-JEPA2 target).
        self.skip_first_frame = bool(skip_first_frame)
        self.semantic_encoder = build_semantic_encoder(name, model_name, input_resolution).to(
            device=self.device, dtype=self.torch_dtype
        )

        temporal_factor = int(self.vae.temporal_downsample_factor)
        num_latent_frames = (self.num_video_frames - 1) // temporal_factor + 1
        num_target_frames = self.num_video_frames
        if self.skip_first_frame:
            num_latent_frames -= 1
            num_target_frames -= 1
        num_target_frames = -(-num_target_frames // self.semantic_encoder.temporal_stride)

        self.semantic_decoder = SemanticLatentDecoder(
            view_names=CAMERA_LAYOUTS[self.camera_layout],
            dit_dim=int(self.video_expert.hidden_dim),
            hidden_dim=int(decoder_hidden_dim),
            target_dim=int(self.semantic_encoder.output_dim),
            num_latent_frames=num_latent_frames,
            num_target_frames=num_target_frames,
        ).to(device=self.device, dtype=self.torch_dtype)
        logger.info(
            "Semantic latent supervision: encoder=%s, views=%s, readout_layer=%d, latent_frames=%d -> target_frames=%d",
            name, self.semantic_decoder.view_names, self.readout_layer, num_latent_frames, num_target_frames,
        )

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 128,
        load_text_encoder: bool = True,
        redirect_common_files: bool = True,
        video_expert_config: dict[str, Any],
        action_expert_config: dict[str, Any],
        action_expert_init_path: Optional[str] = None,
        skip_pretrained_load: bool = False,
        readout_layer: int = 15,
        **kwargs,
    ) -> "SLAP":
        """Load Wan2.2-TI2V-5B components, build both experts and keep only layers [0, readout_layer]."""
        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_expert_config,
            skip_dit_load_from_pretrain=skip_pretrained_load,
            load_text_encoder=load_text_encoder,
        )
        video_expert = components.dit
        action_expert = ActionExpert.from_pretrained(
            config=action_expert_config,
            init_path=action_expert_init_path,
            skip_pretrained_load=skip_pretrained_load,
            device=device,
            torch_dtype=torch_dtype,
        )

        num_layers = len(video_expert.blocks)
        if not 0 <= readout_layer < num_layers:
            raise ValueError(f"`readout_layer` must be in [0, {num_layers - 1}], got {readout_layer}")
        video_expert.blocks = video_expert.blocks[: readout_layer + 1]
        action_expert.blocks = action_expert.blocks[: readout_layer + 1]
        logger.info("Readout layer K=%d: keeping %d/%d layers per expert.", readout_layer, readout_layer + 1, num_layers)

        return cls(
            video_expert=video_expert,
            action_expert=action_expert,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_expert_config["text_dim"]),
            device=device,
            torch_dtype=torch_dtype,
            readout_layer=readout_layer,
            **kwargs,
        )

    def trainable_modules(self) -> list[nn.Module]:
        """Modules optimized during training (the semantic encoder, VAE and text encoder stay frozen)."""
        modules = [self.mot]
        if self.proprio_encoder is not None:
            modules.append(self.proprio_encoder)
        if self.semantic_decoder is not None:
            modules.append(self.semantic_decoder)
        return modules

    # ------------------------------------------------------------------
    # Conditioning
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError("Prompt encoding requires `load_text_encoder=true` (or pass precomputed `context`).")
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # Wan2.2 convention: zero the padded positions, but keep them visible in cross-attention.
        for i, length in enumerate(mask.gt(0).sum(dim=1).long()):
            prompt_emb[i, length:] = 0
        return prompt_emb.to(device=self.device), torch.ones_like(mask)

    def _append_proprio(self, context, context_mask, proprio):
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2 or proprio.shape[1] != self.proprio_dim:
            raise ValueError(f"`proprio` must be [B, {self.proprio_dim}], got shape {tuple(proprio.shape)}")
        token = self.proprio_encoder(proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)).to(context.dtype)
        token_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return torch.cat([context, token], dim=1), torch.cat([context_mask, token_mask], dim=1)

    def _prepare_inference_context(self, prompt, context, context_mask, proprio):
        if (prompt is None) == (context is None):
            raise ValueError("Provide exactly one of `prompt` or `context`/`context_mask`.")
        if prompt is not None:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context_mask is None:
                raise ValueError("`context_mask` must be provided together with `context`.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but the model has no proprio encoder.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            context, context_mask = self._append_proprio(
                context, context_mask, proprio.to(device=self.device, dtype=self.torch_dtype)
            )
        return context, context_mask

    # ------------------------------------------------------------------
    # VAE helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _encode_video_latents(self, video: torch.Tensor, tiled: bool = False) -> torch.Tensor:
        return self.vae.encode(video, device=self.device, tiled=tiled, tile_size=(30, 52), tile_stride=(15, 26))

    @torch.no_grad()
    def _encode_first_frame(self, image: torch.Tensor, tiled: bool = False) -> torch.Tensor:
        """`[1, 3, H, W]` in [-1, 1] -> first-frame latents `[1, C, 1, h, w]`."""
        frame = image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([frame], device=self.device, tiled=tiled, tile_size=(30, 52), tile_stride=(15, 26))
        return z[0].unsqueeze(0) if isinstance(z, list) else z

    def _latent_shape(self, height: int, width: int, num_video_frames: int) -> tuple[int, int, int, int]:
        if height % 16 or width % 16:
            raise ValueError(f"Input image H, W must be multiples of 16, got ({height}, {width})")
        if num_video_frames % 4 != 1:
            raise ValueError(f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}")
        return (
            int(self.vae.model.z_dim),
            (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1,
            height // self.vae.upsampling_factor,
            width // self.vae.upsampling_factor,
        )

    # ------------------------------------------------------------------
    # Vision-action joint attention
    # ------------------------------------------------------------------

    @torch.no_grad()
    def build_attention_mask(self, video_seq_len: int, action_seq_len: int, tokens_per_frame: int, device):
        """video->video: first-frame causal; action->{all video, all action}; video never sees actions."""
        total = video_seq_len + action_seq_len
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len, video_tokens_per_frame=tokens_per_frame, device=device
        )
        mask[video_seq_len:, :] = True
        return mask

    def _joint_forward(self, video_pre: dict, action_pre: dict) -> dict:
        attention_mask = self.build_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        return self.mot(
            tokens={"video": video_pre["tokens"], "action": action_pre["tokens"]},
            attention_mask=attention_mask,
            freqs={"video": video_pre["freqs"], "action": action_pre["freqs"]},
            context={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def build_inputs(self, sample: dict, tiled: bool = False) -> dict:
        video = sample["video"]
        action = sample["action"]
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError(f"`video` must be [B, 3, T, H, W], got shape {tuple(video.shape)}")
        _, _, num_frames, height, width = video.shape
        self._latent_shape(height, width, num_frames)
        if action.ndim != 3 or action.shape[1] % (num_frames - 1) != 0:
            raise ValueError(
                f"`action` must be [B, T_a, D] with T_a divisible by {num_frames - 1}, got {tuple(action.shape)}"
            )

        context = sample["context"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = sample["context_mask"].to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            proprio = sample["proprio"][:, 0, :]
            context, context_mask = self._append_proprio(
                context, context_mask, proprio.to(device=self.device, dtype=self.torch_dtype)
            )

        latents = self._encode_video_latents(
            video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True), tiled=tiled
        )

        def _to_device(key):
            value = sample.get(key)
            return None if value is None else value.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "latents": latents,
            "action": action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            "action_is_pad": _to_device("action_is_pad"),
            "image_is_pad": _to_device("image_is_pad"),
        }

    def _sample_video_timestep(self, batch_size: int, dtype: torch.dtype) -> torch.Tensor:
        """Future video tokens are kept (nearly) pure noise: t >= video_timestep_min."""
        t = self.train_video_scheduler.sample_training_t(batch_size=batch_size, device=self.device, dtype=dtype)
        if self.video_timestep_min is not None:
            t = t.clamp(min=self.video_timestep_min * float(self.train_video_scheduler.num_train_timesteps))
        return t

    def _action_loss(self, pred, target, timestep, action_is_pad):
        per_token = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(per_token.dtype)
            per_sample = (per_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            per_sample = per_token.mean(dim=1)
        weight = self.train_action_scheduler.training_weight(timestep).to(per_sample.device, dtype=per_sample.dtype)
        return (per_sample * weight).mean()

    def _video_loss(self, pred, target, timestep, image_is_pad):
        """Latent flow-matching loss on future frames (only for the video-prediction ablation)."""
        pred, target = pred[:, :, 1:], target[:, :, 1:]
        per_step = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            per_sample = per_step.mean(dim=1)
        else:
            factor = int(self.vae.temporal_downsample_factor)
            latent_is_pad = image_is_pad[:, 1:].reshape(image_is_pad.shape[0], -1, factor).all(dim=2)
            valid = (~latent_is_pad).to(per_step.dtype)
            per_sample = (per_step * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        weight = self.train_video_scheduler.training_weight(timestep).to(per_sample.device, dtype=per_sample.dtype)
        return (per_sample * weight).mean()

    def _semantic_loss(self, video_tokens, grid, video) -> tuple[torch.Tensor, dict]:
        """L_REP between decoded readout-layer features and frozen-encoder features, averaged over views."""
        f, h, w = grid
        video = video.to(self.device)
        if self.skip_first_frame:
            video_tokens = video_tokens[:, h * w:, :]
            video = video[:, :, 1:]
            f -= 1

        losses, metrics = [], {}
        for view, (tokens, view_grid, frames) in split_camera_views(self.camera_layout, video_tokens, (f, h, w), video).items():
            with torch.no_grad():
                target, target_spatial = self.semantic_encoder(frames)
            pred = self.semantic_decoder(view, tokens, view_grid, target_spatial)
            loss = semantic_alignment_loss(pred, target)
            losses.append(loss)
            metrics[f"loss_rep/{view}"] = float(loss.detach())
        return torch.stack(losses).mean(), metrics

    def training_loss(self, sample: dict, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        latents_clean = inputs["latents"]
        action = inputs["action"]
        batch_size = latents_clean.shape[0]

        noise_video = torch.randn_like(latents_clean)
        timestep_video = self._sample_video_timestep(batch_size, latents_clean.dtype)
        latents = self.train_video_scheduler.add_noise(latents_clean, noise_video, timestep_video)
        latents[:, :, 0:1] = latents_clean[:, :, 0:1]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=action.dtype
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(latents, timestep_video, inputs["context"], inputs["context_mask"])
        action_pre = self.action_expert.pre_dit(noisy_action, timestep_action, inputs["context"], inputs["context_mask"])
        tokens = self._joint_forward(video_pre, action_pre)

        pred_action = self.action_expert.post_dit(tokens["action"], action_pre)
        loss_action = self._action_loss(
            pred_action,
            self.train_action_scheduler.training_target(action, noise_action, timestep_action),
            timestep_action,
            inputs["action_is_pad"],
        )
        loss = self.lambda_action * loss_action
        loss_dict = {"loss_action": self.lambda_action * float(loss_action.detach())}

        if self.semantic_decoder is not None:
            loss_rep, rep_metrics = self._semantic_loss(tokens["video"], video_pre["meta"]["grid_size"], sample["video"])
            loss = loss + self.lambda_rep * loss_rep
            loss_dict["loss_rep"] = float(loss_rep.detach())
            loss_dict.update(rep_metrics)

        if self.lambda_video > 0:
            pred_video = self.video_expert.post_dit(tokens["video"], video_pre)
            loss_video = self._video_loss(
                pred_video,
                self.train_video_scheduler.training_target(latents_clean, noise_video, timestep_video),
                timestep_video,
                inputs["image_is_pad"],
            )
            loss = loss + self.lambda_video * loss_video
            loss_dict["loss_video"] = self.lambda_video * float(loss_video.detach())

        return loss, loss_dict

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer_action(
        self,
        input_image: torch.Tensor,
        action_horizon: int,
        prompt: Optional[str] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        num_video_frames: Optional[int] = None,
        num_inference_steps: int = 10,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Predict an action chunk `[action_horizon, action_dim]` from the current observation.

        SLAP (default): the first frame is VAE-encoded, future frames are filled with noise at
        `video_timestep_min` (as in training), the video expert is run once to cache K/V for
        layers 0..K, and only the action tokens are denoised for `num_inference_steps` steps.
        """
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[:2] != (1, 3):
            raise ValueError(f"`input_image` must be [1, 3, H, W] or [3, H, W], got {tuple(input_image.shape)}")
        num_video_frames = self.num_video_frames if num_video_frames is None else int(num_video_frames)
        latent_shape = self._latent_shape(input_image.shape[2], input_image.shape[3], num_video_frames)
        context, context_mask = self._prepare_inference_context(prompt, context, context_mask, proprio)

        if self.joint_video_denoising:
            return self._infer_joint(input_image, action_horizon, latent_shape, context, context_mask,
                                     num_inference_steps, sigma_shift, seed, rand_device, tiled)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn((1, *latent_shape), generator=generator, device=rand_device, dtype=torch.float32)
        latents_video = latents_video.to(device=self.device, dtype=self.torch_dtype)
        latents_video[:, :, 0:1] = self._encode_first_frame(input_image.to(self.device, self.torch_dtype), tiled=tiled)
        t_video = 1.0 if self.video_timestep_min is None else self.video_timestep_min
        timestep_video = torch.tensor(
            [t_video * self.train_video_scheduler.num_train_timesteps], device=self.device, dtype=self.torch_dtype
        )

        video_pre = self.video_expert.pre_dit(latents_video, timestep_video, context, context_mask)
        video_seq_len = video_pre["tokens"].shape[1]
        mask = self.build_attention_mask(
            video_seq_len, action_horizon, int(video_pre["meta"]["tokens_per_frame"]), self.device
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context={"context": video_pre["context"], "mask": video_pre["context_mask"]},
            video_attention_mask=mask[:video_seq_len, :video_seq_len],
        )

        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim), generator=generator, device=rand_device, dtype=torch.float32
        ).to(device=self.device, dtype=self.torch_dtype)
        timesteps, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps, device=self.device, dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(timesteps, deltas):
            action_pre = self.action_expert.pre_dit(
                latents_action, step_t.unsqueeze(0).to(latents_action.dtype), context, context_mask
            )
            action_tokens = self.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context={"context": action_pre["context"], "mask": action_pre["context_mask"]},
                video_kv_cache=video_kv_cache,
                action_attention_mask=mask[video_seq_len:, :],
            )
            pred = self.action_expert.post_dit(action_tokens, action_pre)
            latents_action = self.infer_action_scheduler.step(pred, step_delta, latents_action)

        return {"action": latents_action[0].detach().to(device="cpu", dtype=torch.float32)}

    @torch.no_grad()
    def _infer_joint(self, input_image, action_horizon, latent_shape, context, context_mask,
                     num_inference_steps, sigma_shift, seed, rand_device, tiled):
        """Iterative joint video + action denoising (video flow-matching ablation)."""
        video_gen = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_gen = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn((1, *latent_shape), generator=video_gen, device=rand_device, dtype=torch.float32)
        latents_video = latents_video.to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim), generator=action_gen, device=rand_device, dtype=torch.float32
        ).to(device=self.device, dtype=self.torch_dtype)
        first_frame = self._encode_first_frame(input_image.to(self.device, self.torch_dtype), tiled=tiled)
        latents_video[:, :, 0:1] = first_frame

        schedule_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps, device=self.device, dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        schedule_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps, device=self.device, dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for t_v, d_v, t_a, d_a in zip(*schedule_video, *schedule_action):
            video_pre = self.video_expert.pre_dit(latents_video, t_v.unsqueeze(0), context, context_mask)
            action_pre = self.action_expert.pre_dit(latents_action, t_a.unsqueeze(0), context, context_mask)
            tokens = self._joint_forward(video_pre, action_pre)
            pred_video = self.video_expert.post_dit(tokens["video"], video_pre)
            pred_action = self.action_expert.post_dit(tokens["action"], action_pre)
            latents_video = self.infer_video_scheduler.step(pred_video, d_v, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, d_a, latents_action)
            latents_video[:, :, 0:1] = first_frame

        return {"action": latents_action[0].detach().to(device="cpu", dtype=torch.float32)}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str, step: Optional[int] = None):
        payload = {
            "format": CHECKPOINT_FORMAT,
            "mot": self.mot.state_dict(),
            "readout_layer": self.readout_layer,
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if self.semantic_decoder is not None:
            payload["semantic_decoder"] = self.semantic_decoder.state_dict()
            payload["semantic_encoder_name"] = self.semantic_encoder_name
        torch.save(payload, path)

    def load_checkpoint(self, path: str) -> dict:
        """Load a SLAP checkpoint (also accepts pre-SLAP FastWAM / REPA checkpoints)."""
        payload = torch.load(path, map_location="cpu")
        if "mot" not in payload:
            raise ValueError(f"Checkpoint has no `mot` weights: {path}")

        # Full-depth legacy checkpoints contain blocks above the readout layer; they are unused.
        mot_state = {}
        dropped = 0
        for key, value in payload["mot"].items():
            match = _BLOCK_KEY.match(key)
            if match and int(match.group(2)) >= self.mot.num_layers:
                dropped += 1
                continue
            mot_state[key] = value
        self.mot.load_state_dict(mot_state, strict=True)
        if dropped:
            logger.info("Ignored %d tensors from blocks above readout layer %d.", dropped, self.readout_layer)

        if self.proprio_encoder is not None:
            if "proprio_encoder" not in payload:
                raise ValueError(f"Checkpoint has no `proprio_encoder` weights: {path}")
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)

        if self.semantic_decoder is not None:
            ckpt_encoder = payload.get("semantic_encoder_name", payload.get("repa_encoder_type", "dino"))
            ckpt_encoder = LEGACY_ENCODER_NAMES.get(ckpt_encoder, ckpt_encoder)
            decoder_state = payload.get("semantic_decoder")
            if decoder_state is None:
                decoder_state = convert_legacy_decoder_state(payload, self.camera_layout)
            if ckpt_encoder != self.semantic_encoder_name:
                logger.warning(
                    "Checkpoint decoder targets %s but this run uses %s; keeping a fresh decoder.",
                    ckpt_encoder, self.semantic_encoder_name,
                )
            elif decoder_state:
                self.semantic_decoder.load_state_dict(decoder_state, strict=True)
                logger.info("Loaded semantic latent decoder weights.")
        return payload
