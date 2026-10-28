"""Utils for evaluating policies in LIBERO simulation environments."""

import math
import time
import pathlib

import imageio
from PIL import Image, ImageDraw
import numpy as np
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv

DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


def get_libero_env(task, resolution, seed, env_num=1):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    # Some LIBERO-Plus suites provide an absolute bddl path.
    task_bddl_file = getattr(task, "bddl_file_path", None)
    if task_bddl_file is None:
        task_bddl_file = (
            pathlib.Path(get_libero_path("bddl_files"))
            / task.problem_folder
            / task.bddl_file
        )
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    if env_num > 1:
        env = SubprocVectorEnv([lambda: OffScreenRenderEnv(**env_args) for _ in range(env_num)])
    else:
        env = OffScreenRenderEnv(**env_args)
    env.seed(
        seed
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def get_libero_dummy_action():
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]

def get_libero_image(obs):
    """Extracts image from observations and preprocesses it."""
    # Rotate 180 degrees to match the training data preprocessing.
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    return {
        "image": img,
        "wrist_image": wrist_img
    }

def save_rollout_video(rollout_dir, rollout_images, idx, success, task_description, log_file=None, fps=24):
    """Saves an MP4 replay of an episode."""
    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    mp4_path = f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}--task={processed_task_description}.mp4"
    video_writer = imageio.get_writer(mp4_path, fps=fps)
    for img in rollout_images:
        if isinstance(img, dict):
            image = []
            for key, value in img.items():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                pil_img = Image.fromarray(value_array)
                draw = ImageDraw.Draw(pil_img)
                draw.text((10, 10), f"{key}", fill=(255, 255, 255))
                image.append(np.array(pil_img))
            frame = np.concatenate(image, axis=1)
        elif isinstance(img, Image.Image):
            frame = np.array(img.convert("RGB"))
        else:
            frame = np.array(img)
        video_writer.append_data(frame)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved rollout MP4 at path {mp4_path}\n")
    return mp4_path


def quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def invert_gripper_action(action):
    """
    Flips the sign of the gripper action (last dimension of action vector).
    This is necessary for some environments where -1 = open, +1 = close, since
    the RLDS dataloader aligns gripper actions such that 0 = close, 1 = open.
    """
    action[..., -1] = action[..., -1] * -1.0
    return action


def _plus_base_init_filename(init_states_file: str) -> str:
    """Strip LIBERO-plus suffixes so we match the official base ``.pruned_init``.

    Plus ``_table_`` / ``_tb_`` / ``_view_`` / ``_language_`` / ``_light_``
    variants reuse the official Spatial task-5 file. ``_add_`` / ``_level``
    load ``libero_newobj`` inits and are left alone.
    """
    import re

    name = init_states_file
    if "_add_" in name or "_level" in name:
        return name
    if "_language_" in name:
        return name.split("_language_")[0] + ".pruned_init"
    if "_view_" in name:
        return name.split("_view_")[0] + ".pruned_init"
    if "_light_" in name:
        return name.split("_light_")[0] + ".pruned_init"
    name = re.sub(r"_table_\d+", "", name)
    name = re.sub(r"_tb_\d+", "", name)
    return name


def maybe_load_resettled_inits(task, initial_states, task_id):
    """Swap in locally regenerated seated inits (LIBERO#141 / lerobot#4390).

    Set ``LIBERO_RESETTLED_INIT_DIR`` to a directory with official layout
    ``<problem_folder>/<init_states_file>``. Official files are never
    overwritten. Missing override → task unchanged.
    """
    import os

    import torch

    root = os.environ.get("LIBERO_RESETTLED_INIT_DIR", "").strip()
    if not root:
        return initial_states
    init_name = getattr(task, "init_states_file", "")
    if not init_name:
        return initial_states
    base = _plus_base_init_filename(init_name)
    path = pathlib.Path(root) / task.problem_folder / base
    if not path.is_file():
        return initial_states
    loaded = torch.load(path, weights_only=False)
    if hasattr(loaded, "tolist") and not isinstance(loaded, list):
        loaded = [loaded[i] for i in range(len(loaded))]
    print(f"[eval] resettled inits for task {task_id}: {path}")
    return loaded
