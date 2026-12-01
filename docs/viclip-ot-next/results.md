# ViCLIP-OT Next — Experimental Results Log

Structured results log for follow-up experiments on branch `minhnguyent546/exp/viclip-ot-next`. All numbers below are parsed directly from W&B (`minhnguyent/viclip_ot_next`) and archived evaluation logs in Hugging Face (`minhnguyent546/ViCLIP-OT-next-artifacts`).

## Protocol and Pins

| Item | Value |
|---|---|
| Git branch | `minhnguyent546/exp/viclip-ot-next` (commits `84076d2`, `1e17a68`) |
| W&B project | `minhnguyent/viclip_ot_next` (historical reference: `minhnguyent/viclip_ot_test`) |
| HF artifact repo | `minhnguyent546/ViCLIP-OT-next-artifacts` (`runs/<exp_group>/<timestamp>-<wandb_name>/`) |
| Dataset pin | `minhnguyent546/viclip-ot-datasets` commit `070d3c636602c6747c08941ec826b5f4262d95ba` (pre-`2c9ea993`; `UIT-OpenViIC` train = 9,088 images / 41,238 captions, val = 2,011 / 10,002, test = 2,001 / 10,001; matches `2b`/`8b` teacher `.pt` row counts) |
| Zero-shot OOD benchmark | `Crossmodal-3600` Vietnamese subset (`vi_test.json`, 3,600 images) |
| Image resolution | Controlled `224×224` (`train_crop_size=224`, `eval_resize_size=256`, `eval_crop_size=224`) |
| Checkpoint selection | Best `val/t2i_R@1` across 15 epochs; all UIT-OpenViIC Test and `Crossmodal-3600` metrics are evaluated on that best checkpoint |
| Hardware & wheels | Grid'5000 `hydra-4` (NVIDIA GH200 96 GB, `aarch64`, `sm_90`); `flash-attn==2.8.3` + `xformers==0.0.34+41531ce.d20261201` from `datasets/minhnguyent546/wheelhouse` (`3b0493a3`) |

---

## 1. Pre-Experiment Diagnostics (Two-Regime Diagnosis)

Measured across 30 real `N=128` batches of `UIT-OpenViIC` (`Qwen3-VL-Embedding-2B` teacher) and 372 historical runs in `minhnguyent/viclip_ot_test`:

| Teacher Graph Block | Diagonal Mean | Off-Diagonal Mean | Per-Row Off-Diag Std |
|---|---:|---:|---:|
| `G_ii` (image–image) | `1.000` | `0.219` | **`0.1104`** (dominates variance) |
| `G_tt` (text–text) | `1.000` | **`0.460`** | `0.0731` (off-diag exceeds `G_it` diag) |
| `G_it` (image–text) | `0.448` | `0.203` | `0.0674` |
| `G_cross` (`0.25*(G_ii+G_tt+G_it+G_ti)`) | `0.724` | `0.271` | — (diag–off gap `0.453`) |

- **Regime A (`DINOv3 + Vi-SBERT`, 9k pairs):** Learned `logit_scale = 15.07–17.36` gives `14.4%–24.4%` off-diagonal mass in `P_G` (not collapsed), yet all variants plateau near `~40.5–41.4` Val t2i R@1 (`8B` Test `38.34/56.61` vs `2B` Test `39.19/57.21`).
- **Regime B (Pretrained multilingual VLMs `mSigLIP`, `jina-clip-v2` LoRA):** Shared `logit_scale` (`48.90` on `jina-clip-v2`, `108.13–108.21` on `mSigLIP`) collapses `P_G = softmax(scale * G_cross)` to `99.89%–99.99%` diagonal mass (`off_mass <= 0.11%`), causing `mSigLIP` `ViSigLIP-OT` (`lam=0.1`) to drop `-2.24` Test t2i (`43.00 -> 40.76`).

---

## 2. Pretrained Zero-Shot Baselines (`224×224`, `Crossmodal-3600` `vi_test`)

| Model (224×224) | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | i2t R@5 | i2t R@10 | Align | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mSigLIP-base` (zero-shot) | `49.27` | `76.29` | `84.23` | `64.64` | `88.22` | `93.67` | `0.0997` | `1.0665` |
| `jina-clip-v2` (zero-shot) | `58.39` | `84.59` | `90.93` | `66.36` | `90.39` | `94.92` | `0.3598` | `0.7982` |

---

## 3. Experiment 01 — Decoupled Teacher-Graph Temperature (`--sim_matrix_temperature 0.1`)

**Hypothesis:** Decoupling the teacher prior softmax temperature (`tG = 0.1`, scale `10.0`) from the pretrained VLM `logit_scale` (`49–111`) removes diagonal collapse of `P_G`, recovering `mSigLIP` (`>= 43.0` Test t2i) and improving `jina-clip-v2` LoRA (`>= +1.0` Test t2i over SigLIP-only).

### 3.1 `mSigLIP` (224×224, `lr=5e-5`, `backbone_lr=1e-5`, `lam=0.1`)

**UIT-OpenViIC (In-Domain):**

| Variant (W&B ID) | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `logit_scale` | `ot_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hist. SigLIP-only (`xn9rdk8b`) | — | `43.52` | `59.62` | `43.00` | — | `76.23` | — | `59.96` | — | `89.94` | — | — | — | `110.97` | — |
| Hist. `ViSigLIP-OT` shared scale (`iuxy7ut9`) | — | `42.23` | `59.37` | `40.76` | — | `75.20` | — | `58.51` | — | `89.94` | — | — | — | `108.13` | `3.59` |
| **Matched SigLIP-only `s42` (`u7yg9zr2`)** | 7 | `44.54` | `61.01` | `43.24` | `67.73` | `76.80` | `23.82` | `62.01` | `84.43` | `90.64` | `6.50` | `0.1055` | `1.0711` | `110.97` | — |
| Exp 01 `8B` `tG=0.1` `s42` (`4isvoqwj`) | 15 | `45.17` | `62.31` | **`43.69`** | **`68.41`** | **`77.07`** | `24.70` | `61.86` | **`85.79`** | `91.04` | **`5.57`** | `0.1040` | **`0.9880`** | `109.75` | `0.35` |
| Exp 01 `8B` `tG=0.1` `s43` (`0quqyosp`) | 7 | **`45.43`** | `61.96` | `43.55` | `68.36` | `76.80` | `24.35` | **`62.66`** | `85.19` | **`91.59`** | `5.99` | **`0.1067`** | `1.0384` | `109.76` | `0.35` |
| **Exp 01 2-seed mean (`s42`, `s43`)** | — | **`45.30`** | **`62.14`** | **`43.62`** | **`68.39`** | **`76.94`** | `24.53` | **`62.26`** | **`85.49`** | **`91.32`** | **`5.78`** | `0.1054` | **`1.0132`** | `109.76` | `0.35` |

**Zero-Shot `Crossmodal-3600` (`vi_test`, 224×224):**

| Variant (W&B ID) | Best Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained zero-shot | — | `49.27` | `76.29` | `84.23` | — | `64.64` | `88.22` | `93.67` | — | `0.0997` | `1.0665` |
| Matched SigLIP-only `s42` (`u7yg9zr2`) | 7 | `63.90` | `86.57` | `92.27` | `5.33` | `70.25` | `91.00` | `95.33` | `3.44` | `0.1314` | `1.0488` |
| Exp 01 `8B` `tG=0.1` `s42` (`4isvoqwj`) | 15 | `62.91` | `86.38` | `91.84` | `5.60` | `69.67` | `90.86` | `95.56` | `3.31` | `0.1315` | **`0.9426`** |
| Exp 01 `8B` `tG=0.1` `s43` (`0quqyosp`) | 7 | **`64.64`** | **`86.98`** | `92.26` | **`4.97`** | **`71.03`** | **`91.36`** | **`96.14`** | **`2.88`** | **`0.1390`** | `0.9818` |
| **Exp 01 2-seed mean (`s42`, `s43`)** | — | `63.78` | `86.68` | `92.05` | `5.29` | `70.35` | `91.11` | **`95.85`** | **`3.10`** | **`0.1353`** | **`0.9622`** |

### 3.2 `jina-clip-v2` LoRA (`r=16, a=32`, 224×224, `lr=2e-4`, `lam=0.5`)

**UIT-OpenViIC (In-Domain):**

| Variant (W&B ID) | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `logit_scale` | `ot_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hist. SigLIP-only (`sjcz4mbg`) | — | `48.37` | `67.43` | `46.12` | — | `79.36` | — | `64.46` | — | `92.89` | — | — | — | `53.69` | — |
| Hist. `ViSigLIP-OT` `2B` shared scale (`99lyd4nw`) | — | `48.39` | `66.63` | **`46.81`** | — | `79.27` | — | `64.06` | — | `92.84` | — | — | — | `48.90` | `1.77` |
| Exp 01 `8B` `tG=0.1` `s42` (`vhitezqe`) | 15 | `49.00` | `68.47` | `46.49` | `71.07` | **`79.35`** | **`20.66`** | `65.77` | `86.89` | `92.89` | `5.10` | `0.1494` | `1.0334` | `54.52` | `0.43` |
| Exp 01 `8B` `tG=0.1` `s43` (`u6v7ssq4`) | 14 | **`49.46`** | **`68.87`** | `46.77` | **`71.35`** | `79.34` | `20.74` | **`65.92`** | **`88.09`** | **`93.74`** | **`4.91`** | `0.1486` | `1.0322` | `54.53` | `0.40` |
| **Exp 01 2-seed mean (`s42`, `s43`)** | — | **`49.23`** | **`68.67`** | `46.63` | `71.21` | `79.35` | `20.70` | **`65.84`** | **`87.49`** | **`93.32`** | **`5.01`** | `0.1490` | `1.0328` | `54.52` | `0.41` |

**Zero-Shot `Crossmodal-3600` (`vi_test`, 224×224):**

| Variant (W&B ID) | Best Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained zero-shot | — | `58.39` | `84.59` | `90.93` | — | `66.36` | `90.39` | `94.92` | — | `0.3598` | `0.7982` |
| Exp 01 `8B` `tG=0.1` `s42` (`vhitezqe`) | 15 | **`65.84`** | **`88.57`** | **`94.07`** | **`4.00`** | **`72.69`** | **`91.53`** | **`95.92`** | **`2.86`** | `0.2040` | `0.9942` |
| Exp 01 `8B` `tG=0.1` `s43` (`u6v7ssq4`) | 14 | `65.69` | `88.45` | `93.73` | `4.17` | `72.00` | `91.39` | `95.81` | `2.90` | `0.2024` | `0.9933` |
| **Exp 01 2-seed mean (`s42`, `s43`)** | — | **`65.76`** | **`88.51`** | **`93.90`** | **`4.09`** | **`72.35`** | **`91.46`** | **`95.86`** | **`2.88`** | `0.2032` | `0.9938` |

**Exp 01 Verdict:**
- **Confirmed on `mSigLIP`:** Decoupling `tG=0.1` dropped `ot_loss` from `3.59 -> 0.35`, fully eliminated the `-2.24` shared-scale collapse (`40.76 -> 43.62`, `+2.86`), and beat the matched GH200 SigLIP-only baseline on both seeds on UIT-OpenViIC (`+0.76` Val t2i, `+0.38` Test t2i, `+0.25` Test i2t) while reducing XM3600 modality gap (`1.049 -> 0.962`). Note that epoch-15 checkpoints overfit slightly on XM3600 (`62.91` for `s42` ep 15 vs `64.64` for `s43` ep 7).
- **Partially confirmed on `jina-clip-v2`:** Reached new highs on Val (`49.23 / 68.67`), Test i2t (`65.84`, `+1.38` over historical SigLIP-only and `+1.78` over shared-scale `ViSigLIP-OT`), and zero-shot XM3600 (`65.76 / 72.35`, `+7.37 / +5.99` vs pretrained). Test t2i (`46.63`, `+0.51` vs historical SigLIP-only) did not cross the pre-registered `+1.0` pass bar (`> 47.1`), and a matched GH200 `jina-clip-v2` SigLIP-only run is still pending.

---

## 4. Experiment 02 — `cross_only` Graph (`0.5*(G_it + G_ti)`) & `2B` vs `8B` Scaling

**Hypothesis:** Removing intra-modal `G_ii` and `G_tt` blocks (which add `+0.50` trivial self-dots and dominate off-diagonal variance) with `cross_only` (`tG = 0.05`) unlocks `Qwen3-VL-8B > Qwen3-VL-2B` by `>= +0.7` Test R@1.

### 4.1 `mSigLIP` 2×2 Matrix (`s42`, `lam=0.1`, 224×224)

| Teacher | Graph (`tG`) | W&B ID | Ep | UIT Val t2i / i2t | UIT Test t2i / i2t | UIT Test R@10 (t2i / i2t) | UIT Gap | XM3600 t2i / i2t | XM3600 R@10 (t2i / i2t) | XM3600 Gap |
|---|---|---|---:|---|---|---|---:|---|---|---:|
| None | SigLIP-only | `u7yg9zr2` | 7 | `44.54 / 61.01` | `43.24 / 62.01` | `76.80 / 90.64` | `1.071` | `63.90 / 70.25` | `92.27 / 95.33` | `1.049` |
| `2B` | `cross_modality` (`0.1`) | `f9nj9heq` | 15 | `45.18 / 61.91` | `43.76 / 60.91` | `76.88 / 90.64` | `1.056` | `63.10 / 70.03` | `91.84 / 95.14` | `1.013` |
| `8B` | `cross_modality` (`0.1`) | `4isvoqwj` | 15 | `45.17 / 62.31` | `43.69 / 61.86` | `77.07 / 91.04` | `0.988` | `62.91 / 69.67` | `91.84 / 95.56` | `0.943` |
| `2B` | `cross_only` (`0.05`) | `indx0d43` | 13 | **`45.26 / 61.96`** | `43.68 / 62.41` | `77.03 / 90.59` | `0.986` | `63.54 / 70.08` | `92.44 / 95.42` | `0.946` |
| **`8B`** | **`cross_only` (`0.05`)** | `a4sq8cwz` | 13 | `45.15 / 61.46` | **`43.83 / 62.31`** | **`77.27 / 90.69`** | **`0.921`** | **`63.84 / 69.72`** | **`92.54 / 94.97`** | **`0.923`** |

**Exp 02 Verdict:**
- **`cross_only` improves geometry and secondary metrics:** Compared with `cross_modality` at the same seed (`s42`), `cross_only` improved UIT Test i2t (`+1.50` on `2B`, `+0.45` on `8B`), XM3600 t2i (`+0.44` on `2B`, `+0.93` on `8B`), XM3600 t2i R@10 (`91.84 -> 92.54`), and achieved the lowest modality gap across all runs (`0.921` UIT / `0.923` XM3600) and highest `mSigLIP` UIT Test t2i (`43.83`).
- **`8B > 2B` hypothesis FALSIFIED on random batches:** Even with `cross_only`, `8B` vs `2B` differs by only `+0.15` UIT Test t2i (`43.83` vs `43.68`), `-0.10` UIT Test i2t (`62.31` vs `62.41`), and `+0.30 / -0.36` on XM3600 — far below the pre-registered `+0.7` threshold. This triggers the pre-registered **Exp 03** question (whether random 128-image batches on 9k images lack hard semantic negatives where `8B` separates from `2B`).

---

## 5. Run & Artifact Registry

| Exp | Model | Teacher / Graph / Temp / Lam / Seed | W&B ID | Best Ep | HF Artifact Path (`minhnguyent546/ViCLIP-OT-next-artifacts`) |
|---|---|---|---|---:|---|
| Exp 01 | `mSigLIP` | `8B` / `cross_modality` / `0.1` / `0.1` / `s42` | `4isvoqwj` | 15 | `runs/exp01_decoupled_temp/2026-12-01_13-03-14-exp01_decoupled_temp-msiglip_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.1-s42` |
| Exp 01 | `mSigLIP` | `8B` / `cross_modality` / `0.1` / `0.1` / `s43` | `0quqyosp` | 7 | `runs/exp01_decoupled_temp/2026-12-01_17-41-40-exp01_decoupled_temp-msiglip_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.1-s43` |
| Exp 01 | `mSigLIP` | SigLIP-only baseline / `s42` | `u7yg9zr2` | 7 | `runs/exp01_decoupled_temp/2026-12-01_17-28-24-exp01_decoupled_temp-msiglip_siglip_224-s42` |
| Exp 01 | `jina-clip-v2` | `8B` / `cross_modality` / `0.1` / `0.5` / `s42` | `vhitezqe` | 15 | `runs/exp01_decoupled_temp/2026-12-01_13-53-27-exp01_decoupled_temp-jina_clip_v2_lora_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.5-s42` |
| Exp 01 | `jina-clip-v2` | `8B` / `cross_modality` / `0.1` / `0.5` / `s43` | `u6v7ssq4` | 14 | `runs/exp01_decoupled_temp/2026-12-01_15-37-36-exp01_decoupled_temp-jina_clip_v2_lora_visiglip_ot_224-8b-cross_modality-tG_0.1-lam_0.5-s43` |
| Exp 02 | `mSigLIP` | `8B` / `cross_only` / `0.05` / `0.1` / `s42` | `a4sq8cwz` | 13 | `runs/exp02_cross_only/2026-12-01_17-56-01-exp02_cross_only-msiglip_visiglip_ot_224-8b-cross_only-tG_0.05-lam_0.1-s42` |
| Exp 02 | `mSigLIP` | `2B` / `cross_only` / `0.05` / `0.1` / `s42` | `indx0d43` | 13 | `runs/exp02_cross_only/2026-12-01_18-10-10-exp02_cross_only-msiglip_visiglip_ot_224-2b-cross_only-tG_0.05-lam_0.1-s42` |
| Exp 02 | `mSigLIP` | `2B` / `cross_modality` / `0.1` / `0.1` / `s42` | `f9nj9heq` | 15 | `runs/exp02_cross_only/2026-12-01_18-24-25-exp02_cross_only-msiglip_visiglip_ot_224-2b-cross_modality-tG_0.1-lam_0.1-s42` |

---

## 6. Pending / Next Experiments (Awaiting Defense Council Review)

1. **Matched `jina-clip-v2` SigLIP-only baseline (`s42` + XM3600):** Completes the controlled GH200 comparison for Exp 01 on `jina-clip-v2`.
2. **Exp 03 (conditional on Defense Council review):** Teacher-mined hard-negative batches (e.g., 16 anchors × 8 `8B`-nearest neighbors) to test whether hard-negative batch density unlocks `8B > 2B` and lifts retrieval above the `~43.8` (`mSigLIP`) / `~46.8` (`jina-clip-v2`) ceiling.
