# Artifacts and run registry

Central index of completed runs in W&B (`minhnguyent/viclip_ot_next`), archived checkpoints and logs in Hugging Face (`minhnguyent546/ViCLIP-OT-next-artifacts`), and prebuilt `aarch64` wheels (`datasets/minhnguyent546/wheelhouse`).

## Completed training runs

Every archived directory contains the best `val/t2i_R@1` checkpoint (`.pth`), training log, run metadata, and zero-shot `Crossmodal-3600` evaluation log (`crossmodal3600_vi_test.log`).

| Exp | Model | Teacher / Graph / `tG` / `lam` / Seed | W&B ID | Best Ep | HF path (`minhnguyent546/ViCLIP-OT-next-artifacts`) |
|---|---|---|---|---:|---|
| Exp 01 | `mSigLIP` | SigLIP-only / `s42` | `u7yg9zr2` | 7 | `runs/exp01_decoupled_temp/2026-12-01_17-28-24-exp01_decoupled_temp-msiglip_siglip_224-s42` |
| Exp 01 | `mSigLIP` | `8B` / `cross_modality` / `0.10` / `0.1` / `s42` | `4isvoqwj` | 15 | `runs/exp01_decoupled_temp/2026-12-01_13-03-14-exp01_decoupled_temp-msiglip_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.1-s42` |
| Exp 01 | `mSigLIP` | `8B` / `cross_modality` / `0.10` / `0.1` / `s43` | `0quqyosp` | 7 | `runs/exp01_decoupled_temp/2026-12-01_17-41-40-exp01_decoupled_temp-msiglip_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.1-s43` |
| Exp 01 | `jina-clip-v2` | `8B` / `cross_modality` / `0.10` / `0.5` / `s42` | `vhitezqe` | 15 | `runs/exp01_decoupled_temp/2026-12-01_13-53-27-exp01_decoupled_temp-jina_clip_v2_lora_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.5-s42` |
| Exp 01 | `jina-clip-v2` | `8B` / `cross_modality` / `0.10` / `0.5` / `s43` | `u6v7ssq4` | 14 | `runs/exp01_decoupled_temp/2026-12-01_15-37-36-exp01_decoupled_temp-jina_clip_v2_lora_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.5-s43` |
| Exp 02 | `mSigLIP` | `8B` / `cross_only` / `0.05` / `0.1` / `s42` | `a4sq8cwz` | 13 | `runs/exp02_cross_only/2026-12-01_17-56-01-exp02_cross_only-msiglip_visiglip_ot_224-8b-cross_only-tG_0.05-lam_0.1-s42` |
| Exp 02 | `mSigLIP` | `2B` / `cross_only` / `0.05` / `0.1` / `s42` | `indx0d43` | 13 | `runs/exp02_cross_only/2026-12-01_18-10-10-exp02_cross_only-msiglip_visiglip_ot_224-2b-cross_only-tG_0.05-lam_0.1-s42` |
| Exp 02 | `mSigLIP` | `2B` / `cross_modality` / `0.10` / `0.1` / `s42` | `f9nj9heq` | 15 | `runs/exp02_cross_only/2026-12-01_18-24-25-exp02_cross_only-msiglip_visiglip_ot_224-2b-cross_modality-tG_0.1-lam_0.1-s42` |

## Prebuilt `aarch64` wheels

| Package | Arch / ABI | Status | Wheelhouse path (`datasets/minhnguyent546/wheelhouse`) |
|---|---|---|---|
| `flash-attn==2.8.3` | `sm_90`, `cu128`, `torch 2.9.1`, `cp312`, `glibc 2.41` | GPU-verified on GH200; pinned in `pyproject.toml` (`3b0493a3`) | `flash-attn/aarch64-sm90-cu128-torch2.9.1-cp312/flash_attn-2.8.3-cp312-cp312-linux_aarch64.whl` |
| `xformers` (`v0.0.33.post2` -> `0.0.34+41531ce`) | `sm_90`, `cu128`, `torch 2.9.1`, `cp39-abi3`, `glibc 2.41` | GPU-verified on GH200; pinned in `pyproject.toml` (`3b0493a3`) | `xformers/aarch64-sm90-cu128-torch2.9.1-cp312/xformers-0.0.34+41531ce.d20261201-cp39-abi3-linux_aarch64.whl` |
| `flash-attn==2.8.3` + `xformers==0.0.33.post2` | Multi-arch (`80;90;100;120` / `8.0;8.6;8.9;9.0;10.0;12.0+PTX`), `cu128`, `torch 2.9.1`, `glibc 2.35` (Ubuntu 22.04 Docker) | Building on `grenoble:sasquatch-1` (requires GPU verification before updating `pyproject.toml`) | Planned: `aarch64-cu128-torch2.9.1-cp312-glibc2.35/` |
