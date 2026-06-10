#!/bin/bash
# Short DFlash performance probe for training/inference resource balancing.
#
# The progress bar and TensorBoard logs expose the metrics described in
# docs/performance_metrics.md:
#   thru: realized end-to-end samples/s
#   I:    inference capacity
#   T:    training capacity
#   wait: dispatch wait; high values mean inference is starving training
#   pool: current sample-pool size
#
# Usage:
#   ./examples/qwen3-4b-single-node/perf_test.sh [EXTRA_ARGS...]
#
# Examples:
#   ./examples/qwen3-4b-single-node/perf_test.sh
#   TRAIN_GPUS=5 INFERENCE_GPUS=3 ./examples/qwen3-4b-single-node/perf_test.sh
#   PERF_STEPS=100 PERF_DATA=/path/to/data.jsonl ./examples/qwen3-4b-single-node/perf_test.sh

set -euo pipefail
set -x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
WORKDIR="$(dirname "$ROOT_DIR")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="$WORKDIR/_sglang_v0.5.10.post1/python:$ROOT_DIR:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$WORKDIR/cache/huggingface}"
export TMPDIR="${TMPDIR:-/tmp}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$WORKDIR/cache/compiled_kernels}"
export MOONCAKE_BUILD_DIR="${MOONCAKE_BUILD_DIR:-$WORKDIR/cache/mooncake-bin}"
if [[ -d "$MOONCAKE_BUILD_DIR" ]]; then
    export LD_LIBRARY_PATH="$MOONCAKE_BUILD_DIR/mooncake-store/src:/usr/local/lib/python3.10/dist-packages/mooncake_transfer_engine.libs:$MOONCAKE_BUILD_DIR:${LD_LIBRARY_PATH:-}"
fi
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS="${TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS:-ATEN,TRITON}"
export TORCHSPEC_LOG_LEVEL="${TORCHSPEC_LOG_LEVEL:-INFO}"
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"

CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/qwen3_4b_dflash.yaml}"
PERF_STEPS="${PERF_STEPS:-50}"
PERF_DATA="${PERF_DATA:-/workdir/spectrain/data/huggingface/dflash-forge/train_conversations.jsonl}"
TRAIN_GPUS="${TRAIN_GPUS:-4}"
INFERENCE_GPUS="${INFERENCE_GPUS:-4}"
INFERENCE_GPUS_PER_ENGINE="${INFERENCE_GPUS_PER_ENGINE:-1}"
SGLANG_TP_SIZE="${SGLANG_TP_SIZE:-$INFERENCE_GPUS_PER_ENGINE}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-8}"
INFERENCE_BUFFER_THRESHOLD="${INFERENCE_BUFFER_THRESHOLD:-32}"
MAX_SAMPLE_POOL_SIZE="${MAX_SAMPLE_POOL_SIZE:-64}"

IFS=',' read -ra GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
TOTAL_GPUS="${#GPU_ARRAY[@]}"
if (( TOTAL_GPUS < TRAIN_GPUS + INFERENCE_GPUS )); then
    echo "Need TRAIN_GPUS + INFERENCE_GPUS GPUs, got TOTAL_GPUS=$TOTAL_GPUS" >&2
    exit 1
fi

LOG_DIR="$ROOT_DIR/running_logs"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_FILE="$LOG_DIR/qwen3_4b_dflash_perf_${TIMESTAMP}.log"
OUT_DIR="/workdir/spectrain/outputs/qwen3-4b-dflash-perf/${TIMESTAMP}"
CACHE_DIR="/workdir/spectrain/cache/qwen3-4b-dflash-perf"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=============================================="
echo "Qwen3-4B DFlash Perf Test"
echo "=============================================="
echo "Config:                  $CONFIG_FILE"
echo "Log file:                $LOG_FILE"
echo "Output dir:              $OUT_DIR"
echo "Perf steps:              $PERF_STEPS"
echo "Perf data:               $PERF_DATA"
echo "CUDA_VISIBLE_DEVICES:    $CUDA_VISIBLE_DEVICES"
echo "Training GPUs:           $TRAIN_GPUS"
echo "Inference GPUs:          $INFERENCE_GPUS"
echo "Inference GPUs/engine:   $INFERENCE_GPUS_PER_ENGINE"
echo "SGLang TP size:          $SGLANG_TP_SIZE"
echo "Inference batch size:    $INFERENCE_BATCH_SIZE"
echo "Buffer threshold:        $INFERENCE_BUFFER_THRESHOLD"
echo "Max sample pool size:    $MAX_SAMPLE_POOL_SIZE"
echo "Extra args:              $*"
echo "=============================================="

python3 -m torchspec.train_entry \
    --config "$CONFIG_FILE" \
    dataset.train_data_path="$PERF_DATA" \
    training.num_train_steps="$PERF_STEPS" \
    training.num_epochs=1 \
    training.save_per_epoch=false \
    training.save_interval=1000000 \
    training.training_num_gpus_per_node="$TRAIN_GPUS" \
    inference.inference_num_gpus="$INFERENCE_GPUS" \
    inference.inference_num_gpus_per_engine="$INFERENCE_GPUS_PER_ENGINE" \
    inference.inference_num_gpus_per_node="$TOTAL_GPUS" \
    inference.sglang.tp_size="$SGLANG_TP_SIZE" \
    inference.inference_batch_size="$INFERENCE_BATCH_SIZE" \
    inference.inference_buffer_threshold="$INFERENCE_BUFFER_THRESHOLD" \
    inference.max_sample_pool_size="$MAX_SAMPLE_POOL_SIZE" \
    debug.enable_perf_metrics=true \
    output_dir="$OUT_DIR" \
    cache_dir="$CACHE_DIR" \
    "$@"

echo "=============================================="
echo "Perf test completed"
echo "Review the progress bar/log for: thru, I, T, wait, pool."
echo "Use docs/performance_metrics.md to classify bottlenecks:"
echo "  wait >> 0 and pool near 0: inference bottleneck"
echo "  pool growing and wait near 0: training bottleneck"
echo "=============================================="
