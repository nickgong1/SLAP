#!/usr/bin/env bash
# Evaluate a SLAP checkpoint on RoboTwin 2.0 (clean + randomized phase for every task).
#
#   bash scripts/eval_robotwin.sh <ckpt> [hydra overrides...]
#
#   bash scripts/eval_robotwin.sh $CKPT
#   bash scripts/eval_robotwin.sh $CKPT EVALUATION.task_name=click_alarmclock   # a single task
#   bash scripts/eval_robotwin.sh $CKPT resume=true                             # continue a run
#
# Env: ROBOTWIN_ROOT (default third_party/RoboTwin, assets downloaded), TASK (default slap_robotwin),
#      NUM_GPUS (default 8), MAX_TASKS_PER_GPU (default 2), OUTPUT_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT="${1:?Usage: bash scripts/eval_robotwin.sh <ckpt> [hydra overrides...]}"
shift
TASK="${TASK:-slap_robotwin}"
OUTPUT_DIR="${OUTPUT_DIR:-${SLAP_OUTPUT_ROOT:-./runs}/eval/robotwin/${TASK}}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1

python experiments/robotwin/run_robotwin_manager.py \
  task="${TASK}" \
  ckpt="${CKPT}" \
  EVALUATION.output_dir="${OUTPUT_DIR}" \
  MULTIRUN.num_gpus="${NUM_GPUS:-8}" \
  MULTIRUN.max_tasks_per_gpu="${MAX_TASKS_PER_GPU:-2}" \
  "$@"
