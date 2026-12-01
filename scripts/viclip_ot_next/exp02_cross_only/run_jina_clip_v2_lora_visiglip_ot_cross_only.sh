#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

EXP_GROUP="exp02_cross_only" \
SIM_COMBINE="cross_only" \
SIM_TEMP="${SIM_TEMP:-0.05}" \
TEACHER="${TEACHER:-8b}" \
LAMBDA="${LAMBDA:-0.5}" \
SEED="${SEED:-42}" \
bash scripts/viclip_ot_next/exp01_decoupled_temp/run_jina_clip_v2_lora_visiglip_ot_224.sh
