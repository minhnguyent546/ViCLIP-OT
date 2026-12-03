#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

EXP_GROUP="${EXP_GROUP:-exp04_mechanism_isolation}"
SEED="${SEED:-42}"
TEACHER="${TEACHER:-8b}"
KL_DIRECTION="${KL_DIRECTION:-graph_to_student}"
SIM_COMBINE="${SIM_COMBINE:-cross_only}"
DIAG_MASS="${DIAG_MASS:-0.292}"
SIM_TEMP="${SIM_TEMP:-0.05}"
LAMBDA="${LAMBDA:-0.1}"
TRAIN_CAPTION_TO_USE="${TRAIN_CAPTION_TO_USE:-random}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
NUM_EPOCHS="${NUM_EPOCHS:-120}"
LR_WARMUP_EPOCHS="${LR_WARMUP_EPOCHS:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EVAL_CROSSMODAL3600="${EVAL_CROSSMODAL3600:-1}"
UPLOAD_ARTIFACTS="${UPLOAD_ARTIFACTS:-1}"
HF_REPO_ID="${HF_REPO_ID:-minhnguyent546/ViCLIP-OT-next-artifacts}"

MODEL_CONFIG="./config/model.vit_base_dinov3_sbert_siglip.yaml"
EFF_BS=$((TRAIN_BATCH_SIZE * GRAD_ACCUM))
CHECKPOINTS_DIR="./checkpoints/viclip_ot_next/${EXP_GROUP}"

PRIOR_ARGS=()
if [[ "${SIM_COMBINE}" == "smoothed_identity" ]]; then
  PRIOR_TAG="smoothed_id_d${DIAG_MASS}"
  PRIOR_ARGS+=(--smoothed_identity_diag_mass "${DIAG_MASS}")
else
  PRIOR_TAG="${TEACHER}-${SIM_COMBINE}"
  IMG_EMB="./data/UIT-OpenViIC-embeddings/train_image_embeddings_qwen3_vl_embedding_${TEACHER}.pt"
  CAP_EMB="./data/UIT-OpenViIC-embeddings/train_caption_embeddings_qwen3_vl_embedding_${TEACHER}.pt"
  PRIOR_ARGS+=(
    --precomputed_image_embeddings_path "${IMG_EMB}"
    --precomputed_caption_embeddings_path "${CAP_EMB}"
  )
fi

WANDB_NAME="${EXP_GROUP}-dinov3_sbert_direct_gkl_${KL_DIRECTION}-${PRIOR_TAG}-tG_${SIM_TEMP}-lam_${LAMBDA}-${TRAIN_CAPTION_TO_USE}_n${EFF_BS}-ep${NUM_EPOCHS}-s${SEED}"

uv run --no-sync python -m viclip_ot.train \
  --optimizer adamw \
  --adam_eps 1e-10 \
  --seed "${SEED}" \
  --model_config "${MODEL_CONFIG}" \
  --dataset_dir ./data/UIT-OpenViIC \
  --train_caption_to_use "${TRAIN_CAPTION_TO_USE}" \
  --train_batch_size "${TRAIN_BATCH_SIZE}" \
  --gradient_accum_steps "${GRAD_ACCUM}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --train_crop_size 224 \
  --eval_resize_size 256 \
  --eval_crop_size 224 \
  --checkpoints_dir "${CHECKPOINTS_DIR}" \
  --num_epochs "${NUM_EPOCHS}" \
  --num_workers "${NUM_WORKERS}" \
  --log_file_interval 3 \
  --mixed_precision bf16 \
  --lr 2e-4 \
  --backbone_lr 5e-5 \
  --lock_image \
  --lock_image_last_unfreeze_groups 14 \
  --weight_decay 1e-4 \
  --scheduler one_cycle_lr \
  --min_lr 1e-6 \
  --lr_warmup_epochs "${LR_WARMUP_EPOCHS}" \
  --lr_warmup_method linear \
  --best_checkpoint_metrics t2i_R__1 \
  --save_best_k 1 \
  --save_best_k_only \
  --max_grad_norm 1.0 \
  --wandb_logging \
  --wandb_project viclip_ot_next \
  --wandb_name "${WANDB_NAME}" \
  --sim_graph_regularized_ot \
  --criterion hybrid_sig_lip_direct_graph_kl_loss \
  --direct_graph_kl_loss_direction "${KL_DIRECTION}" \
  --eval_criterion sig_lip_loss \
  --sim_combine_method "${SIM_COMBINE}" \
  --sim_matrix_temperature "${SIM_TEMP}" \
  --hybrid_sig_lip_direct_graph_kl_loss_sig_lip_loss_lambda "${LAMBDA}" \
  "${PRIOR_ARGS[@]}"

if [[ "${EVAL_CROSSMODAL3600}" == "1" ]]; then
  RUN_DIR=$(ls -d "${CHECKPOINTS_DIR}"/[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9]-[0-9][0-9]-[0-9][0-9]-"${WANDB_NAME}" | sort | tail -n 1)
  BEST_CKPT=$(ls -t "${RUN_DIR}"/*.pth | head -n 1)
  MODEL_CONFIG="${MODEL_CONFIG}" \
  CHECKPOINT="${BEST_CKPT}" \
  EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
  OUT_LOG="${RUN_DIR}/crossmodal3600_vi_test.log" \
  bash scripts/viclip_ot_next/eval_zeroshot_crossmodal3600.sh
fi

if [[ "${UPLOAD_ARTIFACTS}" == "1" ]]; then
  uv run --no-sync python scripts/viclip_ot_next/upload_artifact.py \
    --repo_id "${HF_REPO_ID}" \
    --exp_group "${EXP_GROUP}" \
    --run_name "${WANDB_NAME}"
fi
