# Experiment 01: Decoupled teacher-graph temperature

## Objective and setup

Pretrained multilingual VLMs train at high inverse temperatures (`logit_scale ≈ 49` on `jina-clip-v2` and `≈ 108` on `mSigLIP`). Sharing that scale with the teacher similarity graph collapses `P_G = softmax(scale * G_cross)` to an identity matrix (see [01-teacher_graph_diagnostics.md](./01-teacher_graph_diagnostics.md)).

Experiment 01 decouples the prior temperature via `--sim_matrix_temperature 0.1` (`scale = 10.0`), using `Qwen3-VL-Embedding-8B` with `cross_modality` and unbalanced Sinkhorn (`reg = 0.05`, `reg_m = 0.5`). All runs use controlled `224x224` resolution, 15 epochs, `mixed_precision=bf16`, and `train_caption_to_use=all`.

- `mSigLIP`: `lr = 5e-5`, `backbone_lr = 1e-5`, `sig_lip_loss_lambda = 0.1`, `train_batch_size = 128`, `gradient_accum_steps = 1`.
- `jina-clip-v2` LoRA (`r = 16`, `alpha = 32`): `lr = 2e-4`, `backbone_lr = 2e-4`, `sig_lip_loss_lambda = 0.5`, `train_batch_size = 16`, `gradient_accum_steps = 8`, FlashAttention + xFormers enabled.

## 1. Pretrained zero-shot reference (`Crossmodal-3600`, `224x224`)

| Model (224x224) | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | i2t R@5 | i2t R@10 | Align | Modality gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mSigLIP-base` | `49.27` | `76.29` | `84.23` | `64.64` | `88.22` | `93.67` | `0.0997` | `1.0665` |
| `jina-clip-v2` | `58.39` | `84.59` | `90.93` | `66.36` | `90.39` | `94.92` | `0.3598` | `0.7982` |

## 2. `mSigLIP` results

### `UIT-OpenViIC` (in-domain, best `val/t2i_R@1` checkpoint)

| Variant (W&B ID) | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `logit_scale` | `ot_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hist. SigLIP-only (`xn9rdk8b`) | — | `43.52` | `59.62` | `43.00` | — | `76.23` | — | `59.96` | — | `89.94` | — | — | — | `110.97` | — |
| Hist. `ViSigLIP-OT` shared scale (`iuxy7ut9`) | — | `42.23` | `59.37` | `40.76` | — | `75.20` | — | `58.51` | — | `89.94` | — | — | — | `108.13` | `3.59` |
| Matched SigLIP-only `s42` (`u7yg9zr2`) | 7 | `44.54` | `61.01` | `43.24` | `67.73` | `76.80` | `23.82` | `62.01` | `84.43` | `90.64` | `6.50` | `0.1055` | `1.0711` | `110.97` | — |
| Matched SigLIP-only `s43` (`6q14tc5b`) | 7 | `44.91` | `61.91` | `43.71` | `68.12` | `76.91` | `24.03` | `62.96` | `85.14` | `91.04` | `6.51` | `0.1045` | `1.0686` | `110.97` | — |
| Matched SigLIP-only 2-seed mean (`s42`, `s43`) | — | `44.73` | `61.46` | `43.48` | `67.93` | `76.86` | `23.93` | `62.49` | `84.79` | `90.84` | `6.51` | `0.1050` | `1.0699` | `110.97` | — |
| Exp 01 `8B` `tG=0.1` `s42` (`4isvoqwj`) | 15 | `45.17` | `62.31` | `43.69` | `68.41` | `77.07` | `24.70` | `61.86` | `85.79` | `91.04` | `5.57` | `0.1040` | `0.9880` | `109.75` | `0.35` |
| Exp 01 `8B` `tG=0.1` `s43` (`0quqyosp`) | 7 | `45.43` | `61.96` | `43.55` | `68.36` | `76.80` | `24.35` | `62.66` | `85.19` | `91.59` | `5.99` | `0.1067` | `1.0384` | `109.76` | `0.35` |
| Exp 01 2-seed mean (`s42`, `s43`) | — | `45.30` | `62.14` | `43.62` | `68.39` | `76.94` | `24.53` | `62.26` | `85.49` | `91.32` | `5.78` | `0.1054` | `1.0132` | `109.76` | `0.35` |

### `Crossmodal-3600` (`vi_test`, zero-shot OOD)

| Variant (W&B ID) | Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched SigLIP-only `s42` (`u7yg9zr2`) | 7 | `63.90` | `86.57` | `92.27` | `5.33` | `70.25` | `91.00` | `95.33` | `3.44` | `0.1314` | `1.0488` |
| Matched SigLIP-only `s43` (`6q14tc5b`) | 7 | `64.73` | `86.75` | `92.23` | `5.11` | `72.03` | `91.47` | `95.83` | `3.10` | `0.1336` | `1.0429` |
| Matched SigLIP-only 2-seed mean (`s42`, `s43`) | — | `64.32` | `86.66` | `92.25` | `5.22` | `71.14` | `91.24` | `95.58` | `3.27` | `0.1325` | `1.0459` |
| Exp 01 `8B` `tG=0.1` `s42` (`4isvoqwj`) | 15 | `62.91` | `86.38` | `91.84` | `5.60` | `69.67` | `90.86` | `95.56` | `3.31` | `0.1315` | `0.9426` |
| Exp 01 `8B` `tG=0.1` `s43` (`0quqyosp`) | 7 | `64.64` | `86.98` | `92.26` | `4.97` | `71.03` | `91.36` | `96.14` | `2.88` | `0.1390` | `0.9818` |
| Exp 01 2-seed mean (`s42`, `s43`) | — | `63.78` | `86.68` | `92.05` | `5.29` | `70.35` | `91.11` | `95.85` | `3.10` | `0.1353` | `0.9622` |

## 3. `jina-clip-v2` LoRA results

### `UIT-OpenViIC` (in-domain, best `val/t2i_R@1` checkpoint)

| Variant (W&B ID) | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `logit_scale` | `ot_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hist. SigLIP-only (`sjcz4mbg`) | — | `48.37` | `67.43` | `46.12` | — | `79.36` | — | `64.46` | — | `92.89` | — | — | — | `53.69` | — |
| Hist. `ViSigLIP-OT` `2B` shared scale (`99lyd4nw`) | — | `48.39` | `66.63` | `46.81` | — | `79.27` | — | `64.06` | — | `92.84` | — | — | — | `48.90` | `1.77` |
| Exp 01 `8B` `tG=0.1` `s42` (`vhitezqe`) | 15 | `49.00` | `68.47` | `46.49` | `71.07` | `79.35` | `20.66` | `65.77` | `86.89` | `92.89` | `5.10` | `0.1494` | `1.0334` | `54.52` | `0.43` |
| Exp 01 `8B` `tG=0.1` `s43` (`u6v7ssq4`) | 14 | `49.46` | `68.87` | `46.77` | `71.35` | `79.34` | `20.74` | `65.92` | `88.09` | `93.74` | `4.91` | `0.1486` | `1.0322` | `54.53` | `0.40` |
| Exp 01 2-seed mean (`s42`, `s43`) | — | `49.23` | `68.67` | `46.63` | `71.21` | `79.35` | `20.70` | `65.84` | `87.49` | `93.32` | `5.01` | `0.1490` | `1.0328` | `54.52` | `0.41` |

### `Crossmodal-3600` (`vi_test`, zero-shot OOD)

| Variant (W&B ID) | Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp 01 `8B` `tG=0.1` `s42` (`vhitezqe`) | 15 | `65.84` | `88.57` | `94.07` | `4.00` | `72.69` | `91.53` | `95.92` | `2.86` | `0.2040` | `0.9942` |
| Exp 01 `8B` `tG=0.1` `s43` (`u6v7ssq4`) | 14 | `65.69` | `88.45` | `93.73` | `4.17` | `72.00` | `91.39` | `95.81` | `2.90` | `0.2024` | `0.9933` |
| Exp 01 2-seed mean (`s42`, `s43`) | — | `65.76` | `88.51` | `93.90` | `4.09` | `72.35` | `91.46` | `95.86` | `2.88` | `0.2032` | `0.9938` |

## Analysis

- **Shared-scale collapse fix confirmed.** Decoupling `tG = 0.1` drops `ot_loss` from `3.59` to `0.35` on `mSigLIP` and from `1.77` to `0.41` on `jina-clip-v2`. On `mSigLIP`, this eliminates the `-2.24` Test t2i regression (`40.76 -> 43.62`, `+2.86` points). Against the matched 2-seed `mSigLIP` SigLIP-only mean (`43.48 / 62.49` Test, `64.32 / 71.14` `Crossmodal-3600`), Exp 01 improves Val (`+0.57 / +0.68`) and cuts modality gap (`1.070 -> 1.013` on `UIT-OpenViIC`, `1.046 -> 0.962` on `Crossmodal-3600`), while Test retrieval stays nearly tied (`+0.14` t2i / `-0.23` i2t) and `Crossmodal-3600` is slightly lower (`-0.54` t2i / `-0.79` i2t).
- **Overfitting sensitivity in checkpoint selection.** On `mSigLIP`, `val/t2i_R@1` is nearly flat between epochs 7 and 15 (`45.17` to `45.43`). Selecting epoch 7 (`s43`) produces `64.64 / 71.03` on `Crossmodal-3600`, whereas selecting epoch 15 (`s42`) drops OOD performance to `62.91 / 69.67` due to extended passes over the 9k training set (~75 image passes under `train_caption_to_use=all`).
- **Remaining control gap.** For `jina-clip-v2`, the 2-seed mean (`46.63 / 65.84`) improves over historical SigLIP-only (`+0.51` t2i / `+1.38` i2t) and achieves `65.76 / 72.35` zero-shot on `Crossmodal-3600`, but matched GH200 `jina-clip-v2` SigLIP-only baselines (`s42`, `s43`) are still needed to separate true `SIGROT` gain from pipeline variance.
