# ViCLIP-OT-next Experiments

Structured follow-up experiments on branch `minhnguyent546/exp/viclip-ot-next`.

## Tracking and Storage

- **W&B project:** `viclip_ot_next`
- **HF artifact repository:** `minhnguyent546/ViCLIP-OT-next-artifacts`
  - Experiment runs: `runs/<exp_group>/<timestamp>-<wandb_name>/`
  - Prebuilt `aarch64` (`sm_90`-only, `cu128`, `torch 2.9.1`, `cp312`) wheels: `wheels/aarch64-sm90-cu128-torch2.9.1-cp312/` (mirrored in `datasets/minhnguyent546/wheelhouse` under `flash-attn/` and `xformers/` and wired into `pyproject.toml` for `linux` + `aarch64`).
- **Dataset revision pin:** `minhnguyent546/viclip-ot-datasets` at commit
  `070d3c636602c6747c08941ec826b5f4262d95ba` (immediately before `2c9ea993`, so
  `UIT-OpenViIC` row indices match the precomputed `2B` and `8B` teacher embeddings).

## Directory Structure

- `config/viclip_ot_next/`: Model configs specific to follow-up runs (e.g., SDPA
  Jina-CLIP-v2 LoRA config for aarch64/GH200 hosts without FlashAttention/xFormers).
- `scripts/viclip_ot_next/upload_artifact.py`: Uploads a run folder under
  `runs/<exp_group>/<timestamp>-<wandb_name>/` to `minhnguyent546/ViCLIP-OT-next-artifacts`.
- `scripts/viclip_ot_next/exp01_decoupled_temp/`: Tests decoupled
  `--sim_matrix_temperature` on pretrained multilingual VLMs (`jina-clip-v2` LoRA and
  `msiglip`) where shared `logit_scale` (49–110) previously collapsed `P_G` to identity.
- `scripts/viclip_ot_next/exp02_cross_only/`: Tests symmetric cross-modal-only teacher
  graphs `0.5 * (G_it + G_ti)` (`--sim_combine_method cross_only`) comparing `2B` vs `8B`
  teachers without intra-modal `G_ii`/`G_tt` self-dots and anisotropy.
