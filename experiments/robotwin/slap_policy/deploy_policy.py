"""RoboTwin 2.0 policy plugin for SLAP.

`eval_robotwin_single.py` symlinks this directory into `<RoboTwin>/policy/slap_policy`;
RoboTwin's `script/eval_policy.py` then calls `get_model`, `eval` and `reset_model`.
"""

import gc
import logging
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from slap.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from slap.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from slap.runtime import mixed_precision_to_dtype
from slap.utils.config_resolvers import register_default_resolvers

logger = logging.getLogger(__name__)


def _none_like(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"})


def _opt(value: Any, cast):
    return None if _none_like(value) else cast(value)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(image.astype(np.uint8), mode="RGB").resize(size_wh, resample=Image.BILINEAR))


def compose_robotwin_image(observation: Dict[str, Any]) -> np.ndarray:
    """Training layout (camera_layout=robotwin): head camera on top, left | right wrist below. [384, 320, 3]."""
    obs = observation["observation"]
    head = _resize_rgb(obs["head_camera"]["rgb"], (320, 256))
    left = _resize_rgb(obs["left_camera"]["rgb"], (160, 128))
    right = _resize_rgb(obs["right_camera"]["rgb"], (160, 128))
    return np.concatenate([head, np.concatenate([left, right], axis=1)], axis=0)


class SLAPRoboTwinPolicy:
    def __init__(
        self,
        cfg,
        checkpoint_path: str,
        dataset_stats_path: str,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
    ) -> None:
        self.model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()

        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(dataset_stats_path)))

        self.action_horizon = int(action_horizon)
        self.replan_steps = max(1, min(int(replan_steps), self.action_horizon))
        self.infer_kwargs = dict(
            num_inference_steps=int(num_inference_steps),
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )
        self.timing_enabled = bool(timing_enabled)
        self._timing = {"infer_s": 0.0, "sim_s": 0.0}
        self.pending_actions: deque[np.ndarray] = deque()
        self._prompt: Optional[str] = None
        self._context = None
        logger.info("SLAP RoboTwin policy | ckpt=%s | horizon=%d | replan=%d", checkpoint_path,
                    self.action_horizon, self.replan_steps)

    def _context_for(self, instruction: str):
        """Encode once per instruction, then park the T5 encoder on CPU to free GPU memory."""
        prompt = DEFAULT_PROMPT.format(task=instruction)
        if prompt != self._prompt:
            self.model.text_encoder.to(self.model.device)
            with torch.no_grad():
                self._context = self.model.encode_prompt(prompt)
            self._prompt = prompt
            self.model.text_encoder.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
        return self._context

    def _proprio(self, observation: Dict[str, Any]) -> torch.Tensor:
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        key = self.processor.shape_meta["state"][0]["key"]
        batch = {"state": {key: torch.as_tensor(state).unsqueeze(0)}}
        batch = self.processor.normalizer.forward(self.processor.action_state_transform(batch))
        return batch["state"][key]

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image = torch.from_numpy(compose_robotwin_image(observation)).permute(2, 0, 1).unsqueeze(0)
        image = image.to(device=self.model.device, dtype=self.model.torch_dtype) * (2.0 / 255.0) - 1.0
        context, context_mask = self._context_for(instruction)

        start = time.perf_counter()
        with torch.no_grad():
            action = self.model.infer_action(
                input_image=image,
                action_horizon=self.action_horizon,
                context=context,
                context_mask=context_mask,
                proprio=self._proprio(observation),
                **self.infer_kwargs,
            )["action"]
        self._timing["infer_s"] += time.perf_counter() - start

        key = self.processor.shape_meta["action"][0]["key"]
        return self.processor.normalizer.normalizers["action"][key].backward(action.unsqueeze(0)).numpy()[0]

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError("An observation is required when the action queue is empty.")
            chunk = self._infer_action_chunk(observation, task_env.get_instruction())
            self.pending_actions.extend(np.asarray(a, dtype=np.float32) for a in chunk[: self.replan_steps])
        start = time.perf_counter()
        task_env.take_action(self.pending_actions.popleft(), action_type="qpos")
        self._timing["sim_s"] += time.perf_counter() - start

    def reset_timing_rollout(self) -> None:
        self._timing = {"infer_s": 0.0, "sim_s": 0.0}

    def get_timing_rollout(self) -> Dict[str, float]:
        return dict(self._timing)

    def reset(self) -> None:
        self.pending_actions.clear()
        self.reset_timing_rollout()


def _compose_sim_cfg(sim_cfg_name: str, sim_task: Optional[str]):
    register_default_resolvers()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    overrides = [] if _none_like(sim_task) else [f"task={sim_task}"]
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        return compose(config_name=sim_cfg_name, overrides=overrides)


def encode_obs(observation):
    return observation


def get_model(usr_args: Dict[str, Any]) -> SLAPRoboTwinPolicy:
    cfg = _compose_sim_cfg(str(usr_args.get("sim_cfg_name") or "sim_robotwin.yaml"), usr_args.get("sim_task"))
    ev = cfg.EVALUATION

    if _none_like(usr_args.get("ckpt_setting")):
        raise ValueError("`ckpt_setting` (checkpoint path) is required.")
    if _none_like(usr_args.get("dataset_stats_path")):
        raise ValueError("`dataset_stats_path` is required.")
    device = str(usr_args.get("device") or ev.device or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    action_horizon = _opt(usr_args.get("action_horizon"), int) or _opt(ev.action_horizon, int)
    sigma_shift = _opt(usr_args.get("sigma_shift"), float)
    return SLAPRoboTwinPolicy(
        cfg,
        checkpoint_path=str(usr_args["ckpt_setting"]),
        dataset_stats_path=str(usr_args["dataset_stats_path"]),
        device=device,
        model_dtype=mixed_precision_to_dtype(usr_args.get("mixed_precision") or cfg.mixed_precision),
        action_horizon=action_horizon or int(cfg.data.train.num_frames) - 1,
        replan_steps=_opt(usr_args.get("replan_steps"), int) or int(ev.replan_steps),
        num_inference_steps=_opt(usr_args.get("num_inference_steps"), int) or int(ev.num_inference_steps),
        sigma_shift=sigma_shift if sigma_shift is not None else _opt(ev.sigma_shift, float),
        seed=_opt(usr_args.get("seed"), int),
        rand_device=str(usr_args.get("rand_device") or ev.rand_device),
        tiled=_parse_bool(usr_args.get("tiled", ev.tiled)),
        timing_enabled=_parse_bool(usr_args.get("timing_enabled", ev.timing_enabled)),
    )


def eval(TASK_ENV, model: SLAPRoboTwinPolicy, observation):
    model.step(TASK_ENV, encode_obs(observation))


def reset_model(model: SLAPRoboTwinPolicy):
    model.reset()
