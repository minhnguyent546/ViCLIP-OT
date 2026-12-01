#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

MODEL_CONFIG="${MODEL_CONFIG:?Set MODEL_CONFIG (e.g. ./config/model.siglip_base_patch16_224_multilingual.yaml)}"
CHECKPOINT="${CHECKPOINT:-}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
EVAL_CRITERION="${EVAL_CRITERION:-sig_lip_loss}"
OUT_LOG="${OUT_LOG:-}"

CMD=(
  uv run --no-sync python -m viclip_ot.train
  --run_test_only
  --model_config "${MODEL_CONFIG}"
  --dataset_dir ./data/Crossmodal-3600
  --train_split_name vi_test
  --val_split_name vi_test
  --test_split_name vi_test
  --eval_batch_size "${EVAL_BATCH_SIZE}"
  --eval_resize_size 256
  --eval_crop_size 224
  --num_workers 8
  --mixed_precision bf16
  --eval_criterion "${EVAL_CRITERION}"
)

if [[ -n "${CHECKPOINT}" ]]; then
  CMD+=(--from_checkpoint "${CHECKPOINT}")
fi

if [[ -n "${OUT_LOG}" ]]; then
  "${CMD[@]}" 2>&1 | tee "${OUT_LOG}"
else
  "${CMD[@]}"
fi
