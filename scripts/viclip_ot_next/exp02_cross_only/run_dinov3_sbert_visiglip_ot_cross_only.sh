#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

EXP_GROUP="exp02_cross_only"
SEED="${SEED:-42}"
TEACHER="${TEACHER:-8b}"
SIM_TEMP="${SIM_TEMP:-0.1}"
LAMBDA="${LAMBDA:-0.1}"
UPLOAD_ARTIFACTS="${UPLOAD_ARTIFACTS:-1}"
HF_REPO_ID="${HF_REPO_ID:-minhnguyent546/ViCLIP-OT-next-artifacts}"

IMG_EMB="./data/UIT-OpenViIC-embeddings/train_image_embeddings_qwen3_vl_embedding_${TEACHER}.pt"
CAP_EMB="./data/UIT-OpenViIC-embeddings/train_caption_embeddings_qwen3_vl_embedding_${TEACHER}.pt"
WANDB_NAME="${EXP_GROUP}-dinov3_sbert_visiglip_ot-${TEACHER}-cross_only-tG_${SIM_TEMP}-lam_${LAMBDA}-s${SEED}"
CHECKPOINTS_DIR="./checkpoints/viclip_ot_next/${EXP_GROUP}"

uv run --no-sync python -m viclip_ot.train \
  --optimizer adamw \
  --adam_eps 1e-10 \
  --seed "${SEED}" \
  --model_config ./config/model.vit_base_dinov3_sbert_siglip.yaml \
  --dataset_dir ./data/UIT-OpenViIC \
  --train_batch_size 8 \
  --gradient_accum_steps 16 \
  --eval_batch_size 32 \
  --train_crop_size 224 \
  --eval_resize_size 256 \
  --eval_crop_size 224 \
  --checkpoints_dir "${CHECKPOINTS_DIR}" \
  --num_epochs 30 \
  --num_workers 8 \
  --log_file_interval 3 \
  --mixed_precision bf16 \
  --lr 2e-4 \
  --backbone_lr 5e-5 \
  --weight_decay 1e-4 \
  --scheduler one_cycle_lr \
  --min_lr 1e-6 \
  --lr_warmup_epochs 2 \
  --lr_warmup_method linear \
  --best_checkpoint_metrics t2i_R__1 \
  --save_best_k 1 \
  --save_best_k_only \
  --max_grad_norm 1.0 \
  --wandb_logging \
  --wandb_project viclip_ot_next \
  --wandb_name "${WANDB_NAME}" \
  --precomputed_image_embeddings_path "${IMG_EMB}" \
  --precomputed_caption_embeddings_path "${CAP_EMB}" \
  --sim_graph_regularized_ot \
  --sinkhorn_solver sinkhorn_unbalanced \
  --criterion hybrid_sig_lip_tp_loss \
  --eval_criterion sig_lip_loss \
  --sim_combine_method cross_only \
  --sim_matrix_temperature "${SIM_TEMP}" \
  --hybrid_sig_lip_tp_loss_sig_lip_loss_lambda "${LAMBDA}"

if [[ "${UPLOAD_ARTIFACTS}" == "1" ]]; then
  uv run --no-sync python scripts/viclip_ot_next/upload_artifact.py \
    --repo_id "${HF_REPO_ID}" \
    --exp_group "${EXP_GROUP}" \
    --run_name "${WANDB_NAME}"
fi
