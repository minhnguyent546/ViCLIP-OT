# Artifacts and run registry

Central index of completed runs in W&B (`minhnguyent/viclip_ot_next`), archived checkpoints and logs in Hugging Face (`minhnguyent546/ViCLIP-OT-next-artifacts`), and prebuilt `aarch64` wheels (`datasets/minhnguyent546/wheelhouse`).

## Completed training runs

Every archived directory contains the best `val/t2i_R@1` checkpoint (`.pth`), training log, run metadata, and zero-shot `Crossmodal-3600` evaluation log (`crossmodal3600_vi_test.log`).

| Exp | Model | Teacher / Graph / `tG` / `lam` / Seed | W&B ID | Best Ep | HF path (`minhnguyent546/ViCLIP-OT-next-artifacts`) |
|---|---|---|---|---:|---|
| Exp 01 | `mSigLIP` | SigLIP-only / `s42` | `u7yg9zr2` | 7 | `runs/exp01_decoupled_temp/2026-12-01_17-28-24-exp01_decoupled_temp-msiglip_siglip_224-s42` |
| Exp 01 | `mSigLIP` | SigLIP-only / `s43` | `6q14tc5b` | 7 | `runs/exp01_decoupled_temp/2026-12-02_08-00-44-exp01_decoupled_temp-msiglip_siglip_224-s43` |
| Exp 01 | `mSigLIP` | `8B` / `cross_modality` / `0.10` / `0.1` / `s42` | `4isvoqwj` | 15 | `runs/exp01_decoupled_temp/2026-12-01_13-03-14-exp01_decoupled_temp-msiglip_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.1-s42` |
| Exp 01 | `mSigLIP` | `8B` / `cross_modality` / `0.10` / `0.1` / `s43` | `0quqyosp` | 7 | `runs/exp01_decoupled_temp/2026-12-01_17-41-40-exp01_decoupled_temp-msiglip_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.1-s43` |
| Exp 01 | `jina-clip-v2` | SigLIP-only / `s42` | `a7vy2vsb` | 15 | `runs/exp01_decoupled_temp/2026-12-02_13-53-20-exp01-jina_clip_v2_lora_siglip_224-s42` |
| Exp 01 | `jina-clip-v2` | SigLIP-only / `s43` | `kz1kxgy0` | 14 | `runs/exp01_decoupled_temp/2026-12-02_15-36-53-exp01-jina_clip_v2_lora_siglip_224-s43` |
| Exp 01 | `jina-clip-v2` | `8B` / `cross_modality` / `0.10` / `0.5` / `s42` | `vhitezqe` | 15 | `runs/exp01_decoupled_temp/2026-12-01_13-53-27-exp01_decoupled_temp-jina_clip_v2_lora_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.5-s42` |
| Exp 01 | `jina-clip-v2` | `8B` / `cross_modality` / `0.10` / `0.5` / `s43` | `u6v7ssq4` | 14 | `runs/exp01_decoupled_temp/2026-12-01_15-37-36-exp01_decoupled_temp-jina_clip_v2_lora_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.5-s43` |
| Exp 02 | `mSigLIP` | `8B` / `cross_only` / `0.05` / `0.1` / `s42` | `a4sq8cwz` | 13 | `runs/exp02_cross_only/2026-12-01_17-56-01-exp02_cross_only-msiglip_visiglip_ot_224-8b-cross_only-tG_0.05-lam_0.1-s42` |
| Exp 02 | `mSigLIP` | `2B` / `cross_only` / `0.05` / `0.1` / `s42` | `indx0d43` | 13 | `runs/exp02_cross_only/2026-12-01_18-10-10-exp02_cross_only-msiglip_visiglip_ot_224-2b-cross_only-tG_0.05-lam_0.1-s42` |
| Exp 02 | `mSigLIP` | `2B` / `cross_modality` / `0.10` / `0.1` / `s42` | `f9nj9heq` | 15 | `runs/exp02_cross_only/2026-12-01_18-24-25-exp02_cross_only-msiglip_visiglip_ot_224-2b-cross_modality-tG_0.1-lam_0.1-s42` |
| Exp 03 | `DINOv3 + Vi-SBERT` | `8B` / `cross_only` / `0.05` / `0.1` / `random@512` / `s42` | `qptqupmm` | 100 | `runs/exp03_unique_image_batching/2026-12-02_03-55-02-exp03_unique_image_batching-dinov3_sbert_visiglip_ot-8b-cross_only-tG_0.05-lam_0.1-random_n512-ep120-s42` |
| Exp 03 | `DINOv3 + Vi-SBERT` | `8B` / `cross_only` / `0.05` / `0.1` / `random@512` / `s43` | `jwzp85e7` | 94 | `runs/exp03_unique_image_batching/2026-12-02_11-00-06-exp03_unique_image_batching-dinov3_sbert_visiglip_ot-8b-cross_only-tG_0.05-lam_0.1-random_n512-ep120-s43` |
| Exp 03 | `DINOv3 + Vi-SBERT` | `2B` / `cross_only` / `0.05` / `0.1` / `random@512` / `s42` | `riq0xai5` | 97 | `runs/exp03_unique_image_batching/2026-12-02_05-17-10-exp03_unique_image_batching-dinov3_sbert_visiglip_ot-2b-cross_only-tG_0.05-lam_0.1-random_n512-ep120-s42` |
| Exp 03 | `DINOv3 + Vi-SBERT` | `2B` / `cross_only` / `0.05` / `0.1` / `random@512` / `s43` | `rmqmarqu` | 94 | `runs/exp03_unique_image_batching/2026-12-02_12-22-16-exp03_unique_image_batching-dinov3_sbert_visiglip_ot-2b-cross_only-tG_0.05-lam_0.1-random_n512-ep120-s43` |
| Exp 03 | `DINOv3 + Vi-SBERT` | SigLIP-only / `random@512` / `s42` | `nv2g0kyu` | 72 | `runs/exp03_unique_image_batching/2026-12-02_06-39-10-exp03_unique_image_batching-dinov3_sbert_siglip-random_n512-ep120-s42` |
| Exp 03 | `mSigLIP` | `8B` / `cross_only` / `0.05` / `0.1` / `random@512` / `s42` | `2nz9lssq` | 28 | `runs/exp03_unique_image_batching/2026-12-02_09-37-14-exp03_unique_image_batching-msiglip_visiglip_ot_224-8b-cross_only-tG_0.05-lam_0.1-random_n512-ep60-s42` |
| Exp 03 | `mSigLIP` | `2B` / `cross_only` / `0.05` / `0.1` / `random@512` / `s42` | `tfpvntus` | 24 | `runs/exp03_unique_image_batching/2026-12-02_17-21-15-exp03_unique_image_batching-msiglip_visiglip_ot_224-2b-cross_only-tG_0.05-lam_0.1-random_n512-ep60-s42` |
| Exp 03 | `mSigLIP` | SigLIP-only / `random@512` / `s42` | `t4k5tdow` | 15 | `runs/exp03_unique_image_batching/2026-12-02_10-18-49-exp03_unique_image_batching-msiglip_siglip_224-random_n512-ep60-s42` |

## Prebuilt `aarch64` wheels

| Package | Arch / ABI | Status | Wheelhouse path (`datasets/minhnguyent546/wheelhouse`) |
|---|---|---|---|
| `flash-attn==2.8.3` | `sm_80;90;100;120`, `cu128`, `torch 2.9.1`, `cp312`, max `GLIBC_2.32` (Ubuntu 22.04) | GPU-verified on GH200; pinned in `pyproject.toml` (`86158007`) | `flash-attn/aarch64-cu128-torch2.9.1-cp312-glibc2.35/flash_attn-2.8.3-cp312-cp312-linux_aarch64.whl` |
| `xformers==0.0.33.post2` | `sm_80;86;89;90a;100;120+PTX`, `cu128`, `torch 2.9.1`, `cp39-abi3`, max `GLIBC_2.34` (Ubuntu 22.04) | GPU-verified on GH200; pinned in `pyproject.toml` (`86158007`) | `xformers/aarch64-cu128-torch2.9.1-cp312-glibc2.35/xformers-0.0.33.post2-cp39-abi3-linux_aarch64.whl` |
| `flash-attn==2.8.3` + `xformers` (`0.0.34+41531ce`) | Legacy `sm_90`-only, `cu128`, `torch 2.9.1`, `glibc 2.41` | Archived (`3b0493a3`, superseded by multi-arch `glibc 2.35` wheels above) | `*-sm90-cu128-torch2.9.1-cp312/` |
