#!/usr/bin/env bash
# Launch SLAP training with accelerate + DeepSpeed ZeRO-2.
#
#   bash scripts/train.sh <num_gpus> task=slap_libero [hydra overrides...]
#
# Outputs go to ${SLAP_OUTPUT_ROOT:-./runs}/<task>/<timestamp> unless `output_dir=...` is given.
# Multi-node: set NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT (and the same RUN_ID on every node).
set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train.sh <nproc_per_node> task=<task> [hydra overrides...]}"
shift
EXTRA_ARGS=("$@")

TASK_NAME="train"
HAS_OUTPUT_DIR=false
for arg in "${EXTRA_ARGS[@]}"; do
  case "${arg}" in
    task=*) TASK_NAME="${arg#task=}"; TASK_NAME="${TASK_NAME%.yaml}" ;;
    output_dir=*) HAS_OUTPUT_DIR=true ;;
  esac
done

RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
OUTPUT_ARGS=()
if [[ "${HAS_OUTPUT_DIR}" == false ]]; then
  OUTPUT_ARGS+=("output_dir=${SLAP_OUTPUT_ROOT:-./runs}/${TASK_NAME}/${RUN_ID}")
fi

echo "[launch] task=${TASK_NAME} nproc_per_node=${NPROC_PER_NODE} nnodes=${NNODES:-1} run_id=${RUN_ID}"

accelerate launch \
  --config_file scripts/accelerate_configs/accelerate_zero2_ds.yaml \
  --num_processes "$(( NPROC_PER_NODE * ${NNODES:-1} ))" \
  --num_machines "${NNODES:-1}" \
  --machine_rank "${NODE_RANK:-0}" \
  --main_process_ip "${MASTER_ADDR:-127.0.0.1}" \
  --main_process_port "${MASTER_PORT:-29500}" \
  scripts/train.py \
  "${OUTPUT_ARGS[@]}" \
  "wandb.name=${TASK_NAME}" \
  "${EXTRA_ARGS[@]}"
