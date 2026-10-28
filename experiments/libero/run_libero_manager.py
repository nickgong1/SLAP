"""Multi-GPU LIBERO / LIBERO-Plus evaluation.

Builds a `suite,task_id` task list (or reuses `MULTIRUN.task_file`) and starts one persistent
worker per GPU via `run_libero_worker_pool.sh`. Re-running with the same output dir resumes.

    python experiments/libero/run_libero_manager.py task=slap_libero ckpt=<ckpt> \
        EVALUATION.output_dir=<dir> MULTIRUN.num_gpus=8 MULTIRUN.task_suite_names=[libero_spatial]
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from libero.libero import benchmark

WORKER_POOL_SCRIPT = PROJECT_ROOT / "experiments" / "libero" / "run_libero_worker_pool.sh"
MANAGED_KEYS = {"task", "ckpt", "gpu_id", "EVALUATION.output_dir", "EVALUATION.num_trials",
                "EVALUATION.task_suite_name", "EVALUATION.task_id"}


def create_task_file(output_file: Path, task_suite_names: list[str]) -> Path:
    benchmark_dict = benchmark.get_benchmark_dict()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for suite_name in task_suite_names:
        n_tasks = int(benchmark_dict[suite_name]().n_tasks)
        print(f"{suite_name}: {n_tasks} tasks")
        lines += [f"{suite_name},{task_id}\n" for task_id in range(n_tasks)]
    output_file.write_text("".join(lines), encoding="utf-8")
    print(f"Task list: {output_file} ({len(lines)} tasks)")
    return output_file


def worker_overrides() -> list[str]:
    """Forward the user's Hydra overrides to the workers, minus the ones the pool sets itself."""
    keep = []
    for override in HydraConfig.get().overrides.task:
        key = override.split("=", 1)[0].lstrip("+~")
        if key in MANAGED_KEYS or key.split(".", 1)[0] in {"MULTIRUN", "WORKER", "hydra"}:
            continue
        keep.append(override)
    return keep


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("`ckpt` is required.")
    manager = cfg.MULTIRUN
    output_dir = Path(os.path.expandvars(str(cfg.EVALUATION.output_dir))).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    task_file = Path(os.path.expandvars(str(manager.task_file))).expanduser() if manager.task_file else output_dir / "tasks.txt"
    if not task_file.exists():
        create_task_file(task_file, list(manager.task_suite_names))
    OmegaConf.save(config=cfg, f=str(output_dir / "manager_config.yaml"))
    if bool(manager.create_only):
        return

    env = os.environ.copy()
    env.update(
        CONFIG=str(HydraConfig.get().runtime.choices["task"]),
        CKPT=str(cfg.ckpt),
        NUM_GPUS=str(int(manager.num_gpus)),
        NUM_TRIALS=str(int(cfg.EVALUATION.num_trials)),
        OUTPUT_DIR=str(output_dir),
        EXTRA_ARGS=shlex.join(worker_overrides()),
    )
    subprocess.run(["bash", str(WORKER_POOL_SCRIPT), str(task_file)], env=env, cwd=str(PROJECT_ROOT), check=True)


if __name__ == "__main__":
    main()
