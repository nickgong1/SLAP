#!/usr/bin/env bash
# Evaluate a SLAP checkpoint on LIBERO (one persistent worker per GPU).
#
#   bash scripts/eval_libero.sh <ckpt> [suite ...] [-- hydra overrides...]
#
#   CKPT=runs/slap_libero/<run>/checkpoints/weights/step_020000.pt
#   bash scripts/eval_libero.sh $CKPT libero_spatial libero_object libero_goal libero_10
#   TASK=slap_libero_readout8 NUM_GPUS=4 bash scripts/eval_libero.sh $CKPT libero_10
#
# Env: TASK (training task of the checkpoint, default slap_libero), NUM_GPUS (default 8),
#      NUM_TRIALS (default 50), OUTPUT_DIR, LIBERO_RESETTLED_INIT_DIR (optional fixed init states).
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT="${1:?Usage: bash scripts/eval_libero.sh <ckpt> [suite ...] [-- hydra overrides...]}"
shift
SUITES=()
while [[ $# -gt 0 && "$1" != "--" ]]; do SUITES+=("$1"); shift; done
[[ "${1:-}" == "--" ]] && shift
[[ ${#SUITES[@]} -eq 0 ]] && SUITES=(libero_spatial libero_object libero_goal libero_10)

TASK="${TASK:-slap_libero}"
SUITE_LIST="[$(IFS=,; echo "${SUITES[*]}")]"
SUITE_TAG="$(IFS=_; echo "${SUITES[*]}")"
OUTPUT_DIR="${OUTPUT_DIR:-${SLAP_OUTPUT_ROOT:-./runs}/eval/libero/${TASK}/${SUITE_TAG}}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HYDRA_FULL_ERROR=1

python experiments/libero/run_libero_manager.py \
  task="${TASK}" \
  ckpt="${CKPT}" \
  EVALUATION.output_dir="${OUTPUT_DIR}" \
  EVALUATION.num_trials="${NUM_TRIALS:-50}" \
  MULTIRUN.num_gpus="${NUM_GPUS:-8}" \
  MULTIRUN.task_suite_names="${SUITE_LIST}" \
  "$@"
