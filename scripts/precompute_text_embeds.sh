#!/usr/bin/env bash
# Precompute T5 prompt embeddings for a training task (run once per dataset, before training).
#
#   bash scripts/precompute_text_embeds.sh <num_gpus> task=slap_libero
#   bash scripts/precompute_text_embeds.sh 1 task=slap_robotwin
#
# Embeddings are written to `data.train.text_embedding_cache_dir`.
set -euo pipefail
cd "$(dirname "$0")/.."

NUM_GPUS="${1:?Usage: bash scripts/precompute_text_embeds.sh <num_gpus> task=<task> [hydra overrides...]}"
shift
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

torchrun --standalone --nproc_per_node "${NUM_GPUS}" scripts/precompute_text_embeds.py "$@"
