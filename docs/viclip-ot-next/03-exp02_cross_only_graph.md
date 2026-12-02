# Experiment 02: Cross-modal-only teacher graph and teacher scaling

## Objective and setup

In `G_cross = 0.25 * (G_ii + G_tt + G_it + G_ti)`, the intra-modal blocks `G_ii` and `G_tt` add a fixed `+0.50` self-dot to the diagonal and carry higher off-diagonal variance and mean similarity than `G_it` (see [01-teacher_graph_diagnostics.md](./01-teacher_graph_diagnostics.md)).

Experiment 02 tests `--sim_combine_method cross_only`, which constructs the teacher graph from cross-modal terms alone:

`G_cross_only = 0.5 * (G_it + G_ti)`

Because removing the `+0.50` self-dot halves the diagonal-to-off-diagonal gap (`0.453 -> 0.245`), `cross_only` uses `tG = 0.05` while `cross_modality` uses `tG = 0.10`. We evaluate the full `2x2` matrix `{2B, 8B} x {cross_modality, cross_only}` on `mSigLIP` (`224x224`, `s42`, `sig_lip_loss_lambda = 0.1`, `train_caption_to_use=all`, 15 epochs).

## Results (`mSigLIP`, `s42`)

### `UIT-OpenViIC` (in-domain, best `val/t2i_R@1` checkpoint)

| Teacher | Graph (`tG`) | W&B ID | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `ot_loss` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| None | SigLIP-only | `u7yg9zr2` | 7 | `44.54` | `61.01` | `43.24` | `67.73` | `76.80` | `23.82` | `62.01` | `84.43` | `90.64` | `6.50` | `0.1055` | `1.0711` | — |
| `2B` | `cross_modality` (`0.10`) | `f9nj9heq` | 15 | `45.18` | `61.91` | `43.76` | `68.46` | `76.88` | `24.23` | `60.91` | `85.29` | `90.64` | `5.85` | `0.1039` | `1.0555` | `0.30` |
| `8B` | `cross_modality` (`0.10`) | `4isvoqwj` | 15 | `45.17` | `62.31` | `43.69` | `68.41` | `77.07` | `24.70` | `61.86` | `85.79` | `91.04` | `5.57` | `0.1040` | `0.9880` | `0.35` |
| `2B` | `cross_only` (`0.05`) | `indx0d43` | 13 | `45.26` | `61.96` | `43.68` | `68.16` | `77.03` | `23.60` | `62.41` | `84.58` | `90.59` | `6.02` | `0.1048` | `0.9856` | `0.43` |
| `8B` | `cross_only` (`0.05`) | `a4sq8cwz` | 13 | `45.15` | `61.46` | `43.83` | `68.59` | `77.27` | `23.57` | `62.31` | `85.04` | `90.69` | `5.72` | `0.1044` | `0.9214` | `0.45` |

### `Crossmodal-3600` (`vi_test`, zero-shot OOD)

| Teacher | Graph (`tG`) | W&B ID | Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| None | SigLIP-only | `u7yg9zr2` | 7 | `63.90` | `86.57` | `92.27` | `5.33` | `70.25` | `91.00` | `95.33` | `3.44` | `0.1314` | `1.0488` |
| `2B` | `cross_modality` (`0.10`) | `f9nj9heq` | 15 | `63.10` | `86.42` | `91.84` | `5.42` | `70.03` | `90.97` | `95.14` | `3.40` | `0.1300` | `1.0132` |
| `8B` | `cross_modality` (`0.10`) | `4isvoqwj` | 15 | `62.91` | `86.38` | `91.84` | `5.60` | `69.67` | `90.86` | `95.56` | `3.31` | `0.1315` | `0.9426` |
| `2B` | `cross_only` (`0.05`) | `indx0d43` | 13 | `63.54` | `86.84` | `92.44` | `4.91` | `70.08` | `90.75` | `95.42` | `3.55` | `0.1347` | `0.9463` |
| `8B` | `cross_only` (`0.05`) | `a4sq8cwz` | 13 | `63.84` | `87.21` | `92.54` | `4.86` | `69.72` | `90.89` | `94.97` | `3.53` | `0.1375` | `0.9231` |

## Analysis

- **`cross_only` improves embedding geometry and secondary retrieval metrics.** Relative to `cross_modality` at the same seed, `cross_only` improves `UIT-OpenViIC` Test i2t (`+1.50` on `2B`, `+0.45` on `8B`), improves `Crossmodal-3600` t2i (`+0.44` on `2B`, `+0.93` on `8B`) and t2i R@10 (`91.84 -> 92.54`), and reaches the smallest modality gap across all `mSigLIP` runs (`0.921` on `UIT-OpenViIC`, `0.923` on `Crossmodal-3600`) as well as the highest `mSigLIP` `UIT-OpenViIC` Test t2i (`43.83`).
- **`cross_only` does not unlock `8B > 2B` scaling on `mSigLIP` under `train_caption_to_use=all`.** Across the `cross_only` pair, `8B` and `2B` differ by `+0.15` t2i and `-0.10` i2t on `UIT-OpenViIC` Test (`+0.30 / -0.36` on `Crossmodal-3600`), well below the `+0.7` target margin. As detailed in [01-teacher_graph_diagnostics.md](./01-teacher_graph_diagnostics.md), two factors account for this: fine-tuned `mSigLIP` already matches `8B`'s zero-shot `UIT-OpenViIC` Test t2i (`43.83` vs `43.88`), and `train_caption_to_use=all` traps `45.0%` of off-diagonal `cross_only` `8B` mass inside same-image sibling blocks.
