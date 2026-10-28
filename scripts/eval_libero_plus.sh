#!/usr/bin/env bash
# Evaluate a SLAP checkpoint on LIBERO-Plus (1 trial per perturbed task), then aggregate by
# perturbation dimension.
#
#   bash scripts/eval_libero_plus.sh <ckpt> [suite ...] [-- hydra overrides...]
#
#   bash scripts/eval_libero_plus.sh $CKPT libero_spatial libero_object libero_goal libero_10
#   # Only one perturbation dimension:
#   TASK_FILE=experiments/libero_plus/task_lists/tasks_camera.txt bash scripts/eval_libero_plus.sh $CKPT libero_spatial
#
# Env: LIBERO_PLUS_ROOT (LIBERO-plus checkout, must be importable as `libero`), TASK (default
#      slap_libero), NUM_GPUS (default 8), TASK_FILE, OUTPUT_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT="${1:?Usage: bash scripts/eval_libero_plus.sh <ckpt> [suite ...] [-- hydra overrides...]}"
shift
SUITES=()
while [[ $# -gt 0 && "$1" != "--" ]]; do SUITES+=("$1"); shift; done
[[ "${1:-}" == "--" ]] && shift
[[ ${#SUITES[@]} -eq 0 ]] && SUITES=(libero_spatial libero_object libero_goal libero_10)

: "${LIBERO_PLUS_ROOT:?Set LIBERO_PLUS_ROOT to your LIBERO-plus checkout}"
TASK="${TASK:-slap_libero}"
SUITE_LIST="[$(IFS=,; echo "${SUITES[*]}")]"
SUITE_TAG="$(IFS=_; echo "${SUITES[*]}")"
OUTPUT_DIR="${OUTPUT_DIR:-${SLAP_OUTPUT_ROOT:-./runs}/eval/libero_plus/${TASK}/${SUITE_TAG}}"
TASK_FILE_ARGS=()
[[ -n "${TASK_FILE:-}" ]] && TASK_FILE_ARGS=("MULTIRUN.task_file=$(realpath "${TASK_FILE}")")

export PYTHONPATH="$(pwd)/src:${LIBERO_PLUS_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HYDRA_FULL_ERROR=1

python experiments/libero/run_libero_manager.py \
  task="${TASK}" \
  ckpt="${CKPT}" \
  EVALUATION.output_dir="${OUTPUT_DIR}" \
  EVALUATION.num_trials=1 \
  MULTIRUN.num_gpus="${NUM_GPUS:-8}" \
  MULTIRUN.task_suite_names="${SUITE_LIST}" \
  "${TASK_FILE_ARGS[@]}" \
  "$@"

python experiments/libero_plus/summarize_by_perturbation.py \
  --output_dir "${OUTPUT_DIR}" --libero_plus_root "${LIBERO_PLUS_ROOT}"
