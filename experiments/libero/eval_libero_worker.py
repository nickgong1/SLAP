"""Persistent GPU worker: loads SLAP once, then pulls `suite,task_id` lines from a shared queue file.

Used by `run_libero_worker_pool.sh` (LIBERO-Plus has thousands of tasks, so reloading the
model per task would dominate the runtime).

    CUDA_VISIBLE_DEVICES=0 python experiments/libero/eval_libero_worker.py task=slap_libero ckpt=<ckpt> \
        EVALUATION.output_dir=<dir> EVALUATION.num_trials=1 \
        WORKER.gpu_id=0 WORKER.queue_file=<queue.txt> WORKER.done_file=<done.txt>
"""

import fcntl
import logging
import sys
import time
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.eval_libero_single import LiberoPolicy, load_task, run_single_task, write_results
from libero.libero import benchmark
from slap.utils.pytorch_utils import set_global_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _pop_task(queue_file: Path):
    with open(queue_file, "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        lines = [line for line in f.readlines() if line.strip()]
        item = lines.pop(0).strip() if lines else None
        f.seek(0)
        f.writelines(lines)
        f.truncate()
        fcntl.flock(f, fcntl.LOCK_UN)
    if item is None:
        return None
    suite, task_id = item.split(",", 1)
    return suite, int(task_id)


def _record_done(done_file: Path, suite: str, task_id: int, status: str, duration: float):
    with open(done_file, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"{status},{suite},{task_id},{duration:.1f}s\n")
        fcntl.flock(f, fcntl.LOCK_UN)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("`ckpt` is required.")
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    gpu_id = int(cfg.WORKER.gpu_id)
    queue_file, done_file = Path(str(cfg.WORKER.queue_file)), Path(str(cfg.WORKER.done_file))

    load_start = time.time()
    policy = LiberoPolicy(cfg)
    log.info("GPU %d: model loaded in %.1fs", gpu_id, time.time() - load_start)

    benchmark_dict = benchmark.get_benchmark_dict()
    suites = {}
    num_done = 0
    while (item := _pop_task(queue_file)) is not None:
        suite_name, task_id = item
        start = time.time()
        try:
            if suite_name not in suites:
                suites[suite_name] = benchmark_dict[suite_name]()
            task, initial_states = load_task(suites[suite_name], task_id, int(cfg.EVALUATION.num_trials))
            OmegaConf.set_struct(cfg, False)
            cfg.EVALUATION.task_suite_name = suite_name
            cfg.EVALUATION.task_id = task_id
            OmegaConf.set_struct(cfg, True)

            video_dir = Path(cfg.EVALUATION.output_dir) / suite_name / "videos"
            video_dir.mkdir(parents=True, exist_ok=True)
            task_results = run_single_task(task, initial_states, policy, cfg, video_dir)
            write_results(cfg, suite_name, task_id, gpu_id, task_results, start)
            log.info("GPU %d: %s task %d: %d/%d", gpu_id, suite_name, task_id,
                     task_results["successes"], cfg.EVALUATION.num_trials)
            _record_done(done_file, suite_name, task_id, "SUCCESS", time.time() - start)
        except Exception:
            log.exception("GPU %d: %s task %d FAILED", gpu_id, suite_name, task_id)
            _record_done(done_file, suite_name, task_id, "FAILED", time.time() - start)
        num_done += 1
    log.info("GPU %d: queue empty, finished %d tasks.", gpu_id, num_done)


if __name__ == "__main__":
    main()
