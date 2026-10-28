import json
import os
import re
import time
from math import ceil
from pathlib import Path

import torch
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler

logger = get_logger(__name__)


class SLAPTrainer:
    """Accelerate / DeepSpeed ZeRO-2 trainer for SLAP.

    Optimized: the vision-action MoT, the proprio encoder and the semantic latent decoder.
    Frozen: VAE, text encoder and the semantic (DINOv3 / SigLIP2 / V-JEPA2) encoder.
    """

    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.batch_size = int(cfg.batch_size)
        self.num_epochs = int(cfg.num_epochs)
        self.max_steps = None if cfg.max_steps is None else int(cfg.max_steps)
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=str(cfg.mixed_precision).strip().lower(),
            step_scheduler_with_optimizer=False,
        )
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")

        # Freeze everything except the trainable modules before ZeRO builds optimizer state.
        self._apply_train_mode(self.model)
        trainable_params = [p for m in self.model.trainable_modules() for p in m.parameters() if p.requires_grad]
        logger.info("Trainable parameters: %.2fM", sum(p.numel() for p in trainable_params) / 1e6)
        self.optimizer = torch.optim.AdamW(
            trainable_params, lr=self.learning_rate, weight_decay=float(cfg.weight_decay), betas=(0.9, 0.95)
        )

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        self.max_steps = self._estimate_total_train_steps()
        self.scheduler = self._build_scheduler(
            str(cfg.lr_scheduler_type), self.max_steps, warmup_steps=int(self.max_steps * 0.05)
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.weights_dir = os.path.join(self.output_dir, "checkpoints", "weights")
        self.state_dir = os.path.join(self.output_dir, "checkpoints", "state")
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    @property
    def unwrapped_model(self):
        return self.accelerator.unwrap_model(self.model)

    @staticmethod
    def _apply_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        for module in model.trainable_modules():
            module.train()
            module.requires_grad_(True)

    def _init_wandb(self):
        if not bool(self.cfg.wandb.enabled) or not self.accelerator.is_main_process:
            return
        import wandb

        group = self.cfg.wandb.group
        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if group in (None, "null", "") else str(group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is not None:
            self.wandb_run.log(payload, step=self.global_step)

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=int(self.cfg.num_workers),
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, name: str):
        lengths = self.accelerator.gather(
            torch.tensor([len(dataset)], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if not torch.all(lengths == lengths[0]):
            raise RuntimeError(f"{name} length mismatch across ranks: {lengths.cpu().tolist()}")

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(self.max_steps, 1)
        global_batch = max(self.batch_size * self.accelerator.num_processes, 1)
        micro_steps = max(ceil(len(self.train_dataset) / global_batch), 1)
        return max(ceil(micro_steps / self.gradient_accumulation_steps) * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type: str, total_steps: int, warmup_steps: int = 0):
        warmup_steps = min(max(warmup_steps, 0), total_steps - 1)
        remaining = max(total_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main = CosineAnnealingLR(self.optimizer, T_max=remaining, eta_min=self.learning_rate * 0.01)
        elif scheduler_type == "constant":
            main = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining)
        else:
            raise ValueError(f"Unsupported lr_scheduler_type: {scheduler_type}. Expected 'cosine' or 'constant'.")
        if warmup_steps <= 0:
            return main
        warmup = LinearLR(self.optimizer, start_factor=1.0 / warmup_steps, end_factor=1.0, total_iters=warmup_steps)
        return SequentialLR(self.optimizer, schedulers=[warmup, main], milestones=[warmup_steps])

    # ------------------------------------------------------------------
    # Evaluation: validation loss + action error after de-normalization
    # ------------------------------------------------------------------

    def _denormalize_action(self, action: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        processor = self.val_dataset.lerobot_dataset.processor
        batch = {"action": action.reshape(1, *action.shape[-2:]).float().cpu(), "state": proprio.float().cpu()}
        batch = processor.normalizer.backward(processor.action_state_merger.backward(batch))
        merged = {
            "action": {m["key"]: batch["action"][m["key"]].squeeze(0) for m in processor.shape_meta["action"]},
            "state": {m["key"]: batch["state"][m["key"]].squeeze(0) for m in processor.shape_meta["state"]},
        }
        return processor.action_state_merger.forward(merged)["action"]

    @torch.no_grad()
    def evaluate(self):
        model = self.unwrapped_model
        model.eval()
        rng = torch.Generator().manual_seed(self.global_step + self.accelerator.process_index)
        sample = self.val_dataset[torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()]
        batch = {
            k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in sample.items()
        }

        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(batch)
        video = batch["video"][0]
        pred = model.infer_action(
            input_image=video[:, 0].unsqueeze(0),
            action_horizon=int(batch["action"].shape[1]),
            context=batch["context"][0],
            context_mask=batch["context_mask"][0],
            proprio=batch["proprio"][0, 0],
            num_video_frames=int(video.shape[1]),
            num_inference_steps=self.eval_num_inference_steps,
            seed=42,
        )["action"]
        diff = self._denormalize_action(pred, batch["proprio"]) - self._denormalize_action(batch["action"][0], batch["proprio"])
        local = torch.tensor(
            [[float(val_loss), diff.pow(2).mean().item(), diff.abs().mean().item()]],
            device=self.accelerator.device,
        )
        metrics = self.accelerator.gather_for_metrics(local).mean(dim=0)
        self._apply_train_mode(model)
        return {"val_loss": metrics[0].item(), "action_l2": metrics[1].item(), "action_l1": metrics[2].item()}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"
        self.accelerator.wait_for_everyone()
        weights_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        if self.accelerator.is_main_process:
            self.unwrapped_model.save_checkpoint(weights_path, step=self.global_step)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            with open(os.path.join(state_path, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"global_step": self.global_step, "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch}, f, indent=2
                )
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            logger.info("[ckpt] step=%d weights=%s state=%s", self.global_step, weights_path, state_path)

    def _resume(self):
        if not self.cfg.resume:
            return
        path = Path(str(self.cfg.resume))
        if path.is_dir():
            logger.info("Resuming full training state from %s", path)
            self.load_training_state(str(path))
        elif path.exists():
            logger.info("Initializing weights from %s (optimizer/scheduler/step are not restored).", path)
            self.unwrapped_model.load_checkpoint(str(path))
        else:
            raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    def load_training_state(self, state_dir: str):
        # DeepSpeed looks up every frozen parameter by name; frozen semantic-encoder key names can
        # differ across transformers versions, so load module weights non-strictly and restore the
        # (pretrained, frozen) semantic encoder afterwards.
        engine = self.model
        encoder = getattr(self.unwrapped_model, "semantic_encoder", None)
        encoder_state = None if encoder is None else {k: v.clone() for k, v in encoder.state_dict().items()}
        original_load = engine.load_module_state_dict

        def _tolerant_load(checkpoint, strict=True, custom_load_fn=None, fetch_z3_params=False):
            engine.module.load_state_dict(checkpoint["module"], strict=False)
            frozen = checkpoint.get("frozen_param_fragments")
            if frozen is None:
                return
            for param in engine.module.parameters():
                name = engine.param_names.get(param) if not param.requires_grad else None
                if name in frozen:
                    param.data.copy_(frozen[name].data)

        engine.load_module_state_dict = _tolerant_load
        try:
            self.accelerator.load_state(input_dir=state_dir)
        finally:
            engine.load_module_state_dict = original_load
        if encoder_state is not None:
            encoder.load_state_dict(encoder_state)

        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            payload = json.loads(state_file.read_text(encoding="utf-8"))
            self.global_step = int(payload["global_step"])
            self.epoch = int(payload.get("epoch", 0))
            self.batch_in_epoch = int(payload.get("batch_in_epoch", 0))
        else:
            match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
            self.global_step = int(match.group(1)) if match else 0
        self.train_sampler.set_epoch(self.epoch)
        if self.batch_in_epoch > 0:
            self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
        else:
            self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Resumed from %s at step=%d epoch=%d", state_dir, self.global_step, self.epoch)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _log_train(self, loss, loss_dict, grad_norm, start_time, start_step):
        gather = lambda x: float(self.accelerator.gather(torch.tensor([float(x)], device=self.accelerator.device)).mean())
        metrics = {k: gather(v) for k, v in loss_dict.items()}
        global_loss = gather(loss.detach().float())
        global_grad_norm = gather(grad_norm)
        if not (self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process):
            return
        steps_per_sec = max(self.global_step - start_step, 1) / max(time.perf_counter() - start_time, 1e-6)
        eta = int(max(self.max_steps - self.global_step, 0) / max(steps_per_sec, 1e-9))
        lr = float(self.optimizer.param_groups[0]["lr"])
        details = " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
        logger.info(
            "[train] epoch=%d step=%d/%d loss=%.4f %s lr=%.2e %.2f step/s eta=%02d:%02d:%02d",
            self.epoch, self.global_step, self.max_steps, global_loss, details, lr, steps_per_sec,
            eta // 3600, eta % 3600 // 60, eta % 60,
        )
        self._wandb_log(
            {
                "train/loss": global_loss,
                "train/grad_norm": global_grad_norm,
                "train/lr": lr,
                "performance/steps_per_sec": steps_per_sec,
                **{f"train/{k}": v for k, v in metrics.items()},
            }
        )

    def train(self):
        self._apply_train_mode(self.unwrapped_model)
        logger.info("Starting training for %d steps.", self.max_steps)
        data_iter = iter(self.train_loader)
        start_step, start_time = self.global_step, time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.set_epoch(self.epoch)
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    loss, loss_dict = self.unwrapped_model.training_loss(sample)
                self.accelerator.backward(loss)
                if not self.accelerator.sync_gradients:
                    continue

                grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                if not self.accelerator.optimizer_step_was_skipped:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                self._log_train(loss, loss_dict, grad_norm, start_time, start_step)

                if self.eval_every > 0 and self.val_dataset is not None and self.global_step % self.eval_every == 0:
                    metrics = self.evaluate()
                    self.accelerator.wait_for_everyone()
                    if self.accelerator.is_main_process:
                        logger.info("[eval] step=%d %s", self.global_step, " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
                        self._wandb_log({f"eval/{k}": v for k, v in metrics.items()})

                if self.save_every > 0 and self.global_step % self.save_every == 0 and self.global_step < self.max_steps:
                    self.save_checkpoint()

        self.save_checkpoint()
        if self.wandb_run is not None:
            self.wandb_run.finish()
