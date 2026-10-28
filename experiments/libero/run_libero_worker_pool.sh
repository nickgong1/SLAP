#!/bin/bash
# Launch one persistent worker per GPU. Each worker loads the model once
# and pulls tasks from a shared queue file until it's empty.
#
# Normally started by run_libero_manager.py, which sets the required env vars:
#   CONFIG (training task name), CKPT, NUM_GPUS, NUM_TRIALS, OUTPUT_DIR, EXTRA_ARGS
# Re-running with the same OUTPUT_DIR skips tasks that already have a result JSON.
#
# Usage:  bash experiments/libero/run_libero_worker_pool.sh <task_file>

set -euo pipefail

TASK_FILE="$1"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
NUM_GPUS="${NUM_GPUS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/evaluate_results}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$OUTPUT_DIR"

QUEUE_FILE="$OUTPUT_DIR/worker_queue.txt"
DONE_FILE="$OUTPUT_DIR/worker_done.txt"
LOG_DIR="$OUTPUT_DIR/task_logs"
mkdir -p "$LOG_DIR"

TOTAL_TASKS=$(wc -l < "$TASK_FILE")

# Resume support: skip tasks that already have a result JSON in OUTPUT_DIR.
SKIPPED=0
: > "$QUEUE_FILE"
while IFS= read -r line; do
    line="$(echo "$line" | xargs)"
    [ -z "$line" ] && continue
    suite="$(echo "$line" | cut -d, -f1)"
    tid="$(echo "$line" | cut -d, -f2)"
    # A task is considered done if any gpu wrote its result file
    if ls "$OUTPUT_DIR/$suite"/gpu*_task${tid}_results.json 1>/dev/null 2>&1; then
        SKIPPED=$((SKIPPED + 1))
    else
        echo "$line" >> "$QUEUE_FILE"
    fi
done < "$TASK_FILE"

# Preserve existing done file on resume; create if missing
touch "$DONE_FILE"

REMAINING=$(wc -l < "$QUEUE_FILE")
echo "[worker-pool] Tasks: $TOTAL_TASKS total | $SKIPPED already done | $REMAINING remaining | GPUs: $NUM_GPUS"

if [ "$REMAINING" -eq 0 ]; then
    echo "[worker-pool] All tasks already completed. Nothing to do."
    echo "[worker-pool] Generating evaluation report..."
    python experiments/libero/summarize_results.py --output_dir="$OUTPUT_DIR" || true
    exit 0
fi

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    GPU_LIST=$(seq 0 $((NUM_GPUS - 1)))
else
    GPU_LIST=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n')
fi

PIDS=()
for gpu_id in $GPU_LIST; do
    WORKER_LOG="$LOG_DIR/worker_gpu${gpu_id}.log"
    echo "[worker-pool] Launching worker on GPU $gpu_id -> $WORKER_LOG"

    CUDA_VISIBLE_DEVICES=$gpu_id python experiments/libero/eval_libero_worker.py \
        task="$CONFIG" ckpt="$CKPT" \
        EVALUATION.output_dir="$OUTPUT_DIR" \
        EVALUATION.num_trials="$NUM_TRIALS" \
        WORKER.gpu_id="$gpu_id" \
        WORKER.queue_file="$QUEUE_FILE" \
        WORKER.done_file="$DONE_FILE" \
        $EXTRA_ARGS \
        > "$WORKER_LOG" 2>&1 &

    PIDS+=($!)
done

echo "[worker-pool] All ${#PIDS[@]} workers launched. Waiting..."

EXIT_CODE=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        echo "[worker-pool] Worker PID $pid failed"
        EXIT_CODE=1
    fi
done

echo ""
echo "[worker-pool] All workers finished."

DONE_COUNT=$(wc -l < "$DONE_FILE" 2>/dev/null || echo 0)
FAIL_COUNT=$(grep -c "^FAILED" "$DONE_FILE" 2>/dev/null || true)
COMPLETED_TOTAL=$((SKIPPED + DONE_COUNT))
echo "[worker-pool] This run: $DONE_COUNT done | Previously: $SKIPPED | Total: $COMPLETED_TOTAL/$TOTAL_TASKS | Failed: ${FAIL_COUNT:-0}"

if [ "${FAIL_COUNT:-0}" -gt 0 ]; then
    echo "[worker-pool] Failed tasks:"
    grep "^FAILED" "$DONE_FILE"
    EXIT_CODE=2
fi

echo "[worker-pool] Generating evaluation report..."
python experiments/libero/summarize_results.py --output_dir="$OUTPUT_DIR" || true

exit $EXIT_CODE
