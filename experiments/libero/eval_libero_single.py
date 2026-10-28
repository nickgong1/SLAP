"""Evaluate a SLAP checkpoint on one LIBERO (or LIBERO-Plus) task.

    python experiments/libero/eval_libero_single.py task=slap_libero ckpt=/path/to/step_xxx.pt \
        EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.libero.action_ensembler import ActionEnsembler
from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    maybe_load_resettled_inits,
    quat2axisangle,
    save_rollout_video,
)
from libero.libero import benchmark
from slap.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from slap.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from slap.runtime import mixed_precision_to_dtype
from slap.utils.config_resolvers import register_default_resolvers
from slap.utils.pytorch_utils import set_global_seed

register_default_resolvers()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700, "libero_90": 700}


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def get_max_steps(task_suite_name: str) -> int:
    """LIBERO-Plus suites are named `<base suite>_<perturbation>`."""
    for base, steps in MAX_STEPS.items():
        if task_suite_name == base or task_suite_name.startswith(base + "_"):
            return steps
    raise ValueError(f"Unknown task suite: {task_suite_name}")


def resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    """`EVALUATION.dataset_stats_path`, else the `dataset_stats.json` saved next to the training run."""
    candidates = []
    if cfg.EVALUATION.get("dataset_stats_path"):
        candidates.append(Path(os.path.expandvars(str(cfg.EVALUATION.dataset_stats_path))).expanduser())
    ckpt = Path(os.path.expandvars(str(cfg.ckpt))).expanduser()
    candidates += [parent / "dataset_stats.json" for parent in list(ckpt.parents)[:4]]
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError("dataset_stats.json not found; pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json")


class LiberoPolicy:
    """Wraps a SLAP model: observation -> executable LIBERO action chunk."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        device = str(cfg.EVALUATION.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = instantiate(cfg.model, model_dtype=mixed_precision_to_dtype(cfg.mixed_precision), device=device)
        self.model.load_checkpoint(str(cfg.ckpt))
        self.model = self.model.to(device).eval()
        logging.info("Loaded SLAP checkpoint: %s", cfg.ckpt)

        stats_path = resolve_dataset_stats_path(cfg)
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
        logging.info("Using dataset stats: %s", stats_path)

        horizon = cfg.EVALUATION.get("action_horizon")
        self.action_horizon = int(cfg.data.train.num_frames) - 1 if horizon is None else int(horizon)
        self.input_h, self.input_w = (int(x) for x in cfg.data.train.video_size)
        self.num_cameras = int(self.processor.num_output_cameras)
        self._prompt = None
        self._context = None

    def _image_tensor(self, imgs: dict) -> torch.Tensor:
        meta = self.processor.shape_meta["images"]

        def resize(image, camera_idx):
            _, h, w = meta[camera_idx]["shape"]
            return center_crop_resize(image, width=int(w), height=int(h))

        rgb = resize(imgs["image"], 0)
        if self.num_cameras == 2:
            rgb = np.concatenate([rgb, resize(imgs["wrist_image"], 1)], axis=1)
        if rgb.shape[:2] != (self.input_h, self.input_w):
            raise ValueError(f"Model input {rgb.shape[:2]} != data.train.video_size {(self.input_h, self.input_w)}")
        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=self.model.device, dtype=self.model.torch_dtype)
        return x * (2.0 / 255.0) - 1.0

    def _proprio(self, obs: dict) -> torch.Tensor:
        state = np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ).astype(np.float32)
        key = self.processor.shape_meta["state"][0]["key"]
        batch = {"state": {key: torch.as_tensor(state).unsqueeze(0)}}
        batch = self.processor.normalizer.forward(self.processor.action_state_transform(batch))
        return batch["state"][key]

    def _context_for(self, task_description: str):
        prompt = DEFAULT_PROMPT.format(task=task_description)
        if prompt != self._prompt:
            self._context = self.model.encode_prompt(prompt)
            self._prompt = prompt
        return self._context

    @torch.no_grad()
    def predict(self, obs: dict, task_description: str) -> tuple[np.ndarray, dict]:
        imgs = get_libero_image(obs)
        context, context_mask = self._context_for(task_description)
        ev = self.cfg.EVALUATION
        action = self.model.infer_action(
            input_image=self._image_tensor(imgs),
            action_horizon=self.action_horizon,
            context=context,
            context_mask=context_mask,
            proprio=self._proprio(obs),
            num_inference_steps=int(ev.num_inference_steps),
            sigma_shift=None if ev.get("sigma_shift") is None else float(ev.sigma_shift),
            seed=None if self.cfg.get("seed") is None else int(self.cfg.seed),
            rand_device=str(ev.get("rand_device", "cpu")),
            tiled=bool(ev.get("tiled", False)),
        )["action"]

        key = self.processor.shape_meta["action"][0]["key"]
        action = self.processor.normalizer.normalizers["action"][key].backward(action.unsqueeze(0)).numpy()[0]
        # Training data uses gripper 0 = close / 1 = open; LIBERO expects -1 = open / +1 = close.
        action[..., -1] = action[..., -1] * 2 - 1
        action = invert_gripper_action(action)
        if bool(ev.get("binarize_gripper", False)):
            action[..., -1] = np.sign(action[..., -1])
        return action, imgs


def center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    left, top = max((resized.size[0] - width) // 2, 0), max((resized.size[1] - height) // 2, 0)
    return np.asarray(resized.crop((left, top, left + width, top + height)), dtype=np.uint8)


def run_single_episode(env, initial_state, task_description: str, policy: LiberoPolicy, cfg: DictConfig, episode_idx: int):
    ev = cfg.EVALUATION
    max_steps = get_max_steps(ev.task_suite_name)
    replan_steps = int(ev.replan_steps)
    num_steps_wait = int(ev.num_steps_wait)
    ensembler = ActionEnsembler() if bool(ev.get("use_action_ensembler", False)) else None

    env.reset()
    obs = env.set_init_state(initial_state)
    replay_images, pending = [], []
    done = False
    for t in tqdm(range(max_steps + num_steps_wait), desc=f"Episode {episode_idx + 1}"):
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            continue
        if not pending:
            chunk, imgs = policy.predict(obs, task_description)
            if ensembler is not None:
                ensembler.add_actions(chunk, t)
                pending = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending = chunk[:replan_steps].tolist()
        else:
            imgs = get_libero_image(obs)
        replay_images.append(imgs.copy())
        obs, _, done, _ = env.step(pending.pop(0))
        if done:
            break
    return bool(done), replay_images


def run_single_task(task, initial_states, policy: LiberoPolicy, cfg: DictConfig, video_dir: Path) -> dict:
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, cfg.get("seed"))
    results = {"successes": 0, "success_episodes": [], "failure_episodes": [], "task_description": task_description}
    for trial_idx in range(int(cfg.EVALUATION.num_trials)):
        success, replay_images = run_single_episode(env, initial_states[trial_idx], task_description, policy, cfg, trial_idx)
        results["successes"] += int(success)
        results["success_episodes" if success else "failure_episodes"].append(trial_idx)
        save_rollout_video(
            video_dir, replay_images, f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
            success=success, task_description=task_description,
        )
    return results


def load_task(task_suite, task_id: int, num_trials: int):
    task = task_suite.get_task(task_id)
    initial_states = maybe_load_resettled_inits(task, task_suite.get_task_init_states(task_id), task_id)
    initial_states = list(initial_states)
    while len(initial_states) < num_trials:
        initial_states.extend(initial_states[: num_trials - len(initial_states)])
    return task, initial_states


def write_results(cfg: DictConfig, suite_name: str, task_id: int, gpu_id: int, task_results: dict, start: float) -> Path:
    results = {
        "task_suite": suite_name,
        "task_id": task_id,
        "total_episodes": int(cfg.EVALUATION.num_trials),
        "gpu_id": gpu_id,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)),
        "duration": time.time() - start,
        **task_results,
    }
    out_dir = Path(cfg.EVALUATION.output_dir) / suite_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"gpu{gpu_id}_task{task_id}_results.json"
    out_file.write_text(json.dumps(results, indent=4, cls=NumpyEncoder), encoding="utf-8")
    return out_file


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig):
    start = time.time()
    if cfg.ckpt is None:
        raise ValueError("`ckpt` is required.")
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    policy = LiberoPolicy(cfg)
    suite_name, task_id = str(cfg.EVALUATION.task_suite_name), int(cfg.EVALUATION.task_id)
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    task, initial_states = load_task(task_suite, task_id, int(cfg.EVALUATION.num_trials))

    video_dir = Path(cfg.EVALUATION.output_dir) / suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    task_results = run_single_task(task, initial_states, policy, cfg, video_dir)
    write_results(cfg, suite_name, task_id, int(cfg.gpu_id), task_results, start)
    print(f"Task {task_id}: {task_results['successes']}/{cfg.EVALUATION.num_trials} successes ({time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
