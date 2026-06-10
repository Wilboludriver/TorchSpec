# Qwen3-4B DFlash Single-Node

Single-node DFlash training for Qwen3-4B on 8 GPUs.

## Files

- `qwen3_4b_dflash.yaml`: training config, 4 GPUs for training and 4 SGLang replicas for inference.
- `run.sh`: normal training entrypoint.
- `perf_test.sh`: short run with `debug.enable_perf_metrics=true` for resource-balance analysis.

## Data

The prompt-only file below is not suitable for the supervised DFlash config:

```text
/workdir/spectrain/data/huggingface/dflash-forge/train_prompts.jsonl
```

It contains `messages` with user-only turns. The DFlash README expects `conversations` with an assistant turn. The adapted file is:

```text
/workdir/spectrain/data/huggingface/dflash-forge/train_conversations.jsonl
```

It was generated from `filtered_full.jsonl` by keeping rows with a non-empty assistant turn.

## Run

```bash
./examples/qwen3-4b-single-node/run.sh
```

Override common settings:

```bash
TRAIN_GPUS=4 INFERENCE_GPUS=4 ./examples/qwen3-4b-single-node/run.sh training.num_train_steps=100
```

## Perf Probe

```bash
./examples/qwen3-4b-single-node/perf_test.sh
```

Inspect the progress bar/log for `thru`, `I`, `T`, `wait`, and `pool`. Use `docs/performance_metrics.md` to decide whether to move GPUs between training and inference.

## Train With Decode

Prompt-only on-policy DFlash training uses:

```bash
./examples/qwen3-4b-single-node/run_train_with_decode.sh
```

This uses `qwen3_4b_dflash_train_with_decode.yaml`, reads `train_prompts.jsonl`, sets `training.train_with_decode=true`, and keeps EAGLE3 speculative decode disabled.
