#!/bin/bash
# Train Qwen3-4B DFlash with on-policy SGLang decode on a single 8-GPU node.
#
# Usage:
#   ./examples/qwen3-4b-single-node/run_train_with_decode.sh [CONFIG_FILE] [EXTRA_ARGS...]
#
# Examples:
#   ./examples/qwen3-4b-single-node/run_train_with_decode.sh
#   ./examples/qwen3-4b-single-node/run_train_with_decode.sh training.num_train_steps=100

set -euo pipefail
set -x

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
WORKDIR="$(dirname "$ROOT_DIR")"

SGLANG_SOURCE_DIR="${SGLANG_SOURCE_DIR:-$WORKDIR/_sglang_v0.5.10.post1}"
export PYTHONPATH="$SGLANG_SOURCE_DIR/python:$ROOT_DIR:${PYTHONPATH:-}"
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

CONFIG_FILE="${1:-$SCRIPT_DIR/qwen3_4b_dflash_train_with_decode.yaml}"
if [[ -f "$CONFIG_FILE" ]]; then
    shift 1 || true
elif [[ -f "$ROOT_DIR/$CONFIG_FILE" ]]; then
    CONFIG_FILE="$ROOT_DIR/$CONFIG_FILE"
    shift 1 || true
else
    CONFIG_FILE="$SCRIPT_DIR/qwen3_4b_dflash_train_with_decode.yaml"
fi

IFS=',' read -ra GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
TOTAL_GPUS="${#GPU_ARRAY[@]}"
TRAIN_GPUS="${TRAIN_GPUS:-4}"
INFERENCE_GPUS="${INFERENCE_GPUS:-4}"
INFERENCE_GPUS_PER_ENGINE="${INFERENCE_GPUS_PER_ENGINE:-1}"
SGLANG_TP_SIZE="${SGLANG_TP_SIZE:-$INFERENCE_GPUS_PER_ENGINE}"

if (( TOTAL_GPUS < TRAIN_GPUS + INFERENCE_GPUS )); then
    echo "Need TRAIN_GPUS + INFERENCE_GPUS GPUs, got TOTAL_GPUS=$TOTAL_GPUS" >&2
    exit 1
fi

LOG_DIR="$ROOT_DIR/running_logs"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_FILE="$LOG_DIR/qwen3_4b_dflash_train_with_decode_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=============================================="
echo "Qwen3-4B DFlash Train-With-Decode"
echo "=============================================="
echo "Config:                  $CONFIG_FILE"
echo "Log file:                $LOG_FILE"
echo "CUDA_VISIBLE_DEVICES:    $CUDA_VISIBLE_DEVICES"
echo "Total GPUs:              $TOTAL_GPUS"
echo "Training GPUs:           $TRAIN_GPUS"
echo "Inference GPUs:          $INFERENCE_GPUS"
echo "Inference GPUs/engine:   $INFERENCE_GPUS_PER_ENGINE"
echo "SGLang TP size:          $SGLANG_TP_SIZE"
echo "Extra args:              $*"
echo "=============================================="

python3 -m torchspec.train_entry \
    --config "$CONFIG_FILE" \
    training.training_num_gpus_per_node="$TRAIN_GPUS" \
    inference.inference_num_gpus="$INFERENCE_GPUS" \
    inference.inference_num_gpus_per_engine="$INFERENCE_GPUS_PER_ENGINE" \
    inference.inference_num_gpus_per_node="$TOTAL_GPUS" \
    inference.sglang.tp_size="$SGLANG_TP_SIZE" \
    "$@"

echo "=============================================="
echo "Training completed"
echo "=============================================="
