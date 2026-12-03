# Experiment 03: Unique-image large batches (`train_caption_to_use=random`, `N=512`)

## Objective and setup

Under `train_caption_to_use=all`, each image expands across all ~4.54 captions in the same batch, trapping `27.4%` to `86.4%` of off-diagonal teacher-graph mass inside 5x5 same-image sibling blocks and creating a row-variation contradiction against Sinkhorn (see [01-teacher_graph_diagnostics.md](./01-teacher_graph_diagnostics.md)). Offline batch-sampler diagnostics further showed that uniform random batches of `N=512` unique images (`train_caption_to_use=random`) with `cross_only (tG = 0.05)` maximize `KL_full(8B || 2B) = 0.3345`, put `70.8%` of `P_G` mass on distinct inter-image pairs, and eliminate duplicate images per batch without custom sampling code.

Experiment 03 evaluates `train_caption_to_use=random` at `train_batch_size=512` (`gradient_accum_steps=1`) with `cross_only`, `tG = 0.05`, and `sig_lip_loss_lambda = 0.1` across two regimes:

- **`DINOv3 + Vi-SBERT` (2 seeds: `s42`, `s43`):** `120` epochs (`18` steps/epoch = `2,160` optimizer updates, `8` warmup epochs, `OneCycleLR`, `lr = 2e-4`, `backbone_lr = 5e-5`, `--lock_image --lock_image_last_unfreeze_groups 14`), matching the `2,130` updates of `30` epochs at `all@128`. Pre-registered pass bar: `8B - 2B >= +0.7` `UIT-OpenViIC` Test t2i R@1.
- **`mSigLIP` (`224x224`, `s42`):** `60` epochs (`1,080` updates, `8` warmup epochs, `OneCycleLR`, `lr = 5e-5`, `backbone_lr = 1e-5`), matching the `1,065` updates of `15` epochs at `all@128`. Pre-registered gate for adding `2B`: `8B - SigLIP-only >= +1.0` Test t2i R@1 (cleared at `+1.27`).

## 1. `DINOv3 + Vi-SBERT` results (`random@512`, `s42` and `s43`)

### `UIT-OpenViIC` (in-domain, best `val/t2i_R@1` checkpoint)

| Variant | Seed (W&B ID) | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `logit_scale` | `ot_loss` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigLIP-only` | `s42` (`nv2g0kyu`) | 72 | `37.30` | `53.16` | `34.37` | `61.77` | `72.06` | `34.30` | `49.50` | `79.38` | `87.94` | `8.69` | `0.3536` | `0.5878` | `20.62` | — |
| `2B` `cross_only` (`0.05`) | `s42` (`riq0xai5`) | 97 | `40.64` | `57.48` | `38.00` | `65.14` | `74.70` | `32.02` | `57.01` | `82.93` | `91.19` | `6.22` | `0.3142` | `0.6471` | `21.31` | `0.37` |
| `2B` `cross_only` (`0.05`) | `s43` (`rmqmarqu`) | 94 | `39.94` | `58.23` | `37.31` | `65.16` | `74.62` | `30.35` | `56.26` | `83.33` | `90.44` | `6.06` | `0.3140` | `0.6609` | `21.31` | `0.38` |
| **`2B` 2-seed mean** | `s42`, `s43` | — | `40.29` | `57.86` | `37.66` | `65.15` | `74.66` | `31.19` | `56.64` | `83.13` | `90.82` | `6.14` | `0.3141` | `0.6540` | `21.31` | `0.38` |
| `8B` `cross_only` (`0.05`) | `s42` (`qptqupmm`) | 100 | `41.68` | `60.62` | `38.96` | `66.38` | `75.87` | `24.94` | `58.36` | `85.14` | `91.84` | `5.05` | `0.3281` | `0.5626` | `21.15` | `0.37` |
| `8B` `cross_only` (`0.05`) | `s43` (`jwzp85e7`) | 94 | `40.95` | `59.47` | `38.77` | `66.28` | `75.98` | `25.08` | `56.26` | `84.98` | `91.64` | `5.51` | `0.3297` | `0.5663` | `21.15` | `0.37` |
| **`8B` 2-seed mean** | `s42`, `s43` | — | **`41.32`** | **`60.05`** | **`38.87`** | **`66.33`** | **`75.93`** | **`25.01`** | **`57.31`** | **`85.06`** | **`91.74`** | **`5.28`** | `0.3289` | **`0.5645`** | `21.15` | `0.37` |

### `Crossmodal-3600` (`vi_test`, zero-shot OOD)

| Variant | Seed (W&B ID) | Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigLIP-only` | `s42` (`nv2g0kyu`) | 72 | `25.44` | `49.59` | `60.82` | `35.47` | `29.53` | `56.69` | `67.89` | `23.28` | `0.3680` | `0.5984` |
| `2B` `cross_only` (`0.05`) | `s42` (`riq0xai5`) | 97 | `30.35` | `54.87` | `65.71` | `82.95` | `40.50` | `68.03` | `78.36` | `13.22` | `0.3156` | `0.5405` |
| `2B` `cross_only` (`0.05`) | `s43` (`rmqmarqu`) | 94 | `28.22` | `50.39` | `60.07` | `246.95` | `39.61` | `66.50` | `76.69` | `14.89` | `0.2838` | `0.5846` |
| **`2B` 2-seed mean** | `s42`, `s43` | — | `29.29` | `52.63` | `62.89` | `164.95` | `40.06` | `67.27` | `77.53` | `14.06` | `0.2997` | `0.5626` |
| `8B` `cross_only` (`0.05`) | `s42` (`qptqupmm`) | 100 | `31.24` | `55.46` | `66.14` | `74.22` | `41.06` | `68.44` | `78.61` | `13.05` | `0.3185` | `0.4503` |
| `8B` `cross_only` (`0.05`) | `s43` (`jwzp85e7`) | 94 | `29.84` | `54.01` | `64.97` | `54.22` | `40.69` | `67.92` | `78.33` | `12.71` | `0.3197` | `0.4423` |
| **`8B` 2-seed mean** | `s42`, `s43` | — | **`30.54`** | **`54.74`** | **`65.56`** | **`64.22`** | **`40.88`** | **`68.18`** | **`78.47`** | **`12.88`** | `0.3191` | **`0.4463`** |

## 2. `mSigLIP` results (`224x224`, `random@512`, `s42`)

### `UIT-OpenViIC` (in-domain, best `val/t2i_R@1` checkpoint)

| Variant | W&B ID | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `logit_scale` | `ot_loss` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigLIP-only` | `t4k5tdow` | 15 | `44.49` | `59.92` | `42.86` | `67.77` | `76.54` | `23.65` | `61.76` | `84.88` | `91.29` | `6.15` | `0.1077` | `1.0660` | `111.14` | — |
| `2B` `cross_only` (`0.05`) | `tfpvntus` | 24 | `45.58` | `61.46` | `43.56` | `68.16` | `76.69` | `23.88` | `62.51` | `84.33` | `90.19` | `6.08` | `0.1065` | `1.0189` | `109.74` | `0.41` |
| `8B` `cross_only` (`0.05`) | `2nz9lssq` | 28 | **`45.98`** | **`62.75`** | **`44.13`** | **`68.38`** | **`77.10`** | `24.11` | `62.31` | `84.38` | `90.39` | **`5.75`** | `0.1071` | **`0.9421`** | `109.22` | `0.41` |

### `Crossmodal-3600` (`vi_test`, zero-shot OOD)

| Variant | W&B ID | Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigLIP-only` | `t4k5tdow` | 15 | `64.61` | `87.27` | `92.83` | `4.99` | `71.25` | `91.19` | `95.44` | `3.27` | `0.1355` | `1.0442` |
| `2B` `cross_only` (`0.05`) | `tfpvntus` | 24 | `63.88` | `86.90` | `92.30` | `4.84` | `70.69` | `90.67` | `95.42` | `3.43` | `0.1377` | `0.9663` |
| `8B` `cross_only` (`0.05`) | `2nz9lssq` | 28 | `64.20` | `86.69` | `92.52` | `5.01` | `70.56` | `90.75` | `95.25` | `3.23` | `0.1402` | **`0.9208`** |

## Analysis

- **2-seed `8B > 2B` replication passes cleanly on `DINOv3 + Vi-SBERT`.** Across `s42` and `s43`, `8B` beats `2B` by `+1.03` t2i / `+2.19` i2t on `UIT-OpenViIC` Val (`+1.04` and `+1.01` t2i), `+1.21` t2i / `+0.68` i2t on `UIT-OpenViIC` Test (`+0.96` on `s42`, `+1.46` on `s43`, both well above the `+0.7` bar; modality gap `-0.090`), and `+1.25` t2i / `+0.82` i2t on zero-shot `Crossmodal-3600` (`+0.89` and `+1.62` t2i; MeanR `164.95 -> 64.22`; modality gap `-0.116`).
- **Regularization vs teacher-quality decomposition.** Relative to `SigLIP-only` (`s42`, `nv2g0kyu`), `2B` alone accounts for `+3.63` of the `+4.59` Test t2i gain despite scoring below the student zero-shot (`32.15` vs `38.00`), and its in-domain Test gap (`0.647`) exceeds `SigLIP-only` (`0.588`). Under `random@512`, `SIGROT` thus provides a large structural regularization gain plus ~`1.2` points of teacher-quality scaling when moving from `2B` to `8B`.
- **`random@512` also widens `8B > 2B` and sets a new `mSigLIP` high (`s42`).** On `mSigLIP`, `8B` `random@512` reaches `45.98 / 62.75` Val and `44.13 / 62.31` Test (`+1.27` Test t2i over `random@512` `SigLIP-only`, `+0.57` Test t2i and `-0.077` gap over `random@512` `2B`, and `+0.30` Test t2i / `+0.36` OOD t2i over `all@128` `cross_only` `8B`), widening `8B - 2B` nearly 4x relative to `all@128` (`+0.15 -> +0.57` Test t2i). On `Crossmodal-3600`, `8B` (`64.20 / 70.56`) still trails `SigLIP-only` (`64.61 / 71.25`, selected earlier at epoch 15) while beating `2B` on t2i (`+0.32`) and reaching the lowest modality gap (`0.921`).
- **Remaining comparison gap.** Historical `DINOv3 + Vi-SBERT` `all@128` runs (`38.34 / 56.61` `8B`, `39.19 / 57.21` `2B`) used an older pipeline, shared scale, and `cross_modality`; a same-pipeline `all@128` `cross_only` control (plus `s43` on `mSigLIP` `random@512` and a decoupled-`tG` standalone `DirectGraphKL` ablation) remains the cleanest follow-up if needed for the paper tables.
