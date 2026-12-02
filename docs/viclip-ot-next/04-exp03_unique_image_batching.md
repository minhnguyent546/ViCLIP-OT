# Experiment 03: Unique-image large batches (`train_caption_to_use=random`, `N=512`)

## Objective and setup

Under `train_caption_to_use=all`, each image expands across all ~4.54 captions in the same batch, trapping `27.4%` to `86.4%` of off-diagonal teacher-graph mass inside 5x5 same-image sibling blocks and creating a row-variation contradiction against Sinkhorn (see [01-teacher_graph_diagnostics.md](./01-teacher_graph_diagnostics.md)). Offline batch-sampler diagnostics further showed that uniform random batches of `N=512` unique images (`train_caption_to_use=random`) with `cross_only (tG = 0.05)` maximize `KL_full(8B || 2B) = 0.3345`, put `70.8%` of `P_G` mass on distinct inter-image pairs, and eliminate duplicate images per batch without custom sampling code.

Experiment 03 evaluates `train_caption_to_use=random` at `train_batch_size=512` (`gradient_accum_steps=1`) with `cross_only`, `tG = 0.05`, and `sig_lip_loss_lambda = 0.1` on `DINOv3 + Vi-SBERT`, where the student (`38.34 / 56.61` historically under `all@128`) sits `5.54` t2i points below the zero-shot `8B` teacher (`43.88 / 60.17`).

- **Matched optimizer budget:** `120` epochs (`18` steps/epoch = `2,160` optimizer updates, `8` warmup epochs, `OneCycleLR`, `lr = 2e-4`, `backbone_lr = 5e-5`, `--lock_image --lock_image_last_unfreeze_groups 14`, `seed = 42`), matching the `2,130` updates of `30` epochs at `all@128`.
- **Pre-registered pass bar:** `8B - 2B >= +0.7` `UIT-OpenViIC` Test t2i R@1.

## Results (`DINOv3 + Vi-SBERT`, `random@512`, `s42`)

### `UIT-OpenViIC` (in-domain, best `val/t2i_R@1` checkpoint)

| Variant | W&B ID | Ep | Val t2i R@1 | Val i2t R@1 | Test t2i R@1 | Test t2i R@5 | Test t2i R@10 | Test t2i MeanR | Test i2t R@1 | Test i2t R@5 | Test i2t R@10 | Test i2t MeanR | Align | Gap | `logit_scale` | `ot_loss` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigLIP-only` | `nv2g0kyu` | 72 | `37.30` | `53.16` | `34.37` | `61.77` | `72.06` | `34.30` | `49.50` | `79.38` | `87.94` | `8.69` | `0.3536` | `0.5878` | `20.62` | — |
| `2B` `cross_only` (`0.05`) | `riq0xai5` | 97 | `40.64` | `57.48` | `38.00` | `65.14` | `74.70` | `32.02` | `57.01` | `82.93` | `91.19` | `6.22` | `0.3142` | `0.6471` | `21.31` | `0.37` |
| `8B` `cross_only` (`0.05`) | `qptqupmm` | 100 | `41.68` | `60.62` | `38.96` | `66.38` | `75.87` | `24.94` | `58.36` | `85.14` | `91.84` | `5.05` | `0.3281` | `0.5626` | `21.15` | `0.37` |

### `Crossmodal-3600` (`vi_test`, zero-shot OOD)

| Variant | W&B ID | Ep | t2i R@1 | t2i R@5 | t2i R@10 | t2i MeanR | i2t R@1 | i2t R@5 | i2t R@10 | i2t MeanR | Align | Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigLIP-only` | `nv2g0kyu` | 72 | `25.44` | `49.59` | `60.82` | `35.47` | `29.53` | `56.69` | `67.89` | `23.28` | `0.3680` | `0.5984` |
| `2B` `cross_only` (`0.05`) | `riq0xai5` | 97 | `30.35` | `54.87` | `65.71` | `82.95` | `40.50` | `68.03` | `78.36` | `13.22` | `0.3156` | `0.5405` |
| `8B` `cross_only` (`0.05`) | `qptqupmm` | 100 | `31.24` | `55.46` | `66.14` | `74.22` | `41.06` | `68.44` | `78.61` | `13.05` | `0.3185` | `0.4503` |

## Partial `mSigLIP` signal (incomplete run)

An `mSigLIP` `random@512` `8B` `cross_only (0.05)` run (`h3m82l51`, `60` epochs, `8` warmup, `s42`) stopped at epoch 30/60 due to job walltime and is not archived. Before termination it reached `46.01` Val t2i R@1 (`43.75` Test t2i at epoch 27; `43.88` Test t2i at epoch 28), exceeding all prior `all@128` `mSigLIP` validation peaks (`45.43`). Both `mSigLIP` `random@512` runs (`8B` and `SigLIP-only`) are queued for a clean full rerun.

## Analysis

- **Consistent `8B > 2B` separation across every split and direction (seed 42).** Under `random@512` with `cross_only (tG = 0.05)`, `8B` outperforms `2B` by `+1.04` t2i / `+3.14` i2t on `UIT-OpenViIC` Val, `+0.96` t2i / `+1.35` i2t on `UIT-OpenViIC` Test (mean rank `32.02 -> 24.94` t2i and `6.22 -> 5.05` i2t; modality gap `-0.084`), and `+0.89` t2i / `+0.56` i2t on zero-shot `Crossmodal-3600` (modality gap `-0.090`). This passes the pre-registered `+0.7` bar, though it currently rests on a single seed (`s42`) and requires `s43` replication before locking the claim.
- **Regularization vs teacher-quality decomposition.** Relative to `SigLIP-only` (`nv2g0kyu`), `ViSigLIP-OT (8B)` adds `+4.59` t2i / `+8.86` i2t on `UIT-OpenViIC` Test and `+5.80` t2i / `+11.53` i2t on zero-shot `Crossmodal-3600` (OOD gap `0.598 -> 0.450`). Notably, `2B` alone accounts for `+3.63` of the `+4.59` Test t2i lift despite scoring below the student zero-shot (`32.15` vs `38.00`), and its in-domain Test gap (`0.647`) exceeds `SigLIP-only` (`0.588`). Most of `SIGROT`'s lift at `random@512` is therefore structural regularization, with ~1 pt attributable to stronger `8B` teacher supervision.
- **Open comparison against same-pipeline `all@128`.** Historical `all@128` runs (`38.34 / 56.61` `8B`, `39.19 / 57.21` `2B`) used an older pipeline, shared scale, and `cross_modality`, so they cannot be compared directly against `random@512` in a controlled table. A matched GH200 `all@128` `cross_only` control is needed to measure whether `random@512` trades away multi-positive `SigLipLoss` density (suggested by `SigLIP-only` landing at `34.37 / 49.50`).
