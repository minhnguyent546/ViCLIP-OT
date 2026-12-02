# Teacher-graph diagnostics

This document records offline measurements on the precomputed `Qwen3-VL-Embedding-2B` and `8B` teacher embeddings for `UIT-OpenViIC` (dataset commit `070d3c636602c6747c08941ec826b5f4262d95ba`). Pair indexing follows `viclip_ot/dataset.py` (`sorted(image_id)`, contiguous `pair_ids`), verified by checking that sibling captions of the same image share image-embedding cosine similarity `>= 0.9989` (`2B`) and `1.0000` (`8B`).

## 1. Zero-shot teacher retrieval on `UIT-OpenViIC` Test

Evaluated on the exact `UIT-OpenViIC` test split (2,001 unique images, 10,001 captions) using the same `i2t` and `t2i` ranking definitions as `viclip_ot/utils/metrics.py`.

| Teacher (zero-shot) | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | i2t R@5 | i2t R@10 | Modality gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-Embedding-2B` | `32.15` | `54.13` | `63.02` | `39.73` | `66.42` | `76.86` | `0.434` |
| `Qwen3-VL-Embedding-8B` | `43.88` | `66.33` | `74.83` | `60.17` | `83.36` | `90.40` | `0.329` |

`Qwen3-VL-Embedding-8B` outperforms `2B` by `+11.73` t2i R@1 and `+20.44` i2t R@1. Comparing these ceilings against fine-tuned students explains the two distinct distillation regimes:

- `DINOv3 + Vi-SBERT` (`38.34 / 56.61` Test) remains `5.54` t2i and `3.56` i2t points below the `8B` teacher.
- Fine-tuned `mSigLIP` (`43.83 / 62.31` Test) already matches the `8B` teacher on t2i and exceeds it on i2t.
- Fine-tuned `jina-clip-v2` LoRA (`46.63 / 65.84` Test) exceeds the `8B` teacher by `+2.75` t2i and `+5.67` i2t.

On in-domain `UIT-OpenViIC`, `8B` cannot pull pretrained VLMs substantially past its own retrieval accuracy, though its much smaller modality gap (`0.329` vs `1.071` for `mSigLIP`) still provides structural regularization.

## 2. Similarity-graph blocks and shared-scale collapse

Across 30 random `N=128` unique-pair batches of `Qwen3-VL-Embedding-2B`, the four blocks of `G_cross = 0.25 * (G_ii + G_tt + G_it + G_ti)` have very different scales and spreads:

| Block | Diagonal mean | Off-diagonal mean | Per-row off-diagonal std |
|---|---:|---:|---:|
| `G_ii` (image-image) | `1.000` | `0.219` | `0.1104` |
| `G_tt` (text-text) | `1.000` | `0.460` | `0.0731` |
| `G_it` (image-text) | `0.448` | `0.203` | `0.0674` |
| `G_cross` | `0.724` | `0.271` | (diag minus off-diag gap: `0.453`) |

Two properties stand out:

1. Intra-modal terms dominate `G_cross`. `G_ii` carries the largest off-diagonal variance (`0.1104`), `G_tt` off-diagonal similarities (`0.460`) exceed matched `G_it` diagonal pairs (`0.448`), and the self-dot diagonals of `G_ii` and `G_tt` add a fixed `+0.50` boost to the diagonal of `G_cross`.
2. Sharing the student `logit_scale` in `P_G = softmax(scale * G_cross)` collapses the prior whenever the student operates at high inverse temperature.

| Model family | Learned `logit_scale` | Equivalent `tG` | Diagonal mass in `P_G` | Off-diagonal mass | `H(P_G) / log(N)` |
|---|---:|---:|---:|---:|---:|
| Uncoupled (`tG = 0.20`) | `5.0` | `0.200` | `6.9%` | `93.1%` | `0.968` |
| Uncoupled (`tG = 0.10`) | `10.0` | `0.100` | `36.6%` | `63.4%` | `0.719` |
| `DINOv3 + Vi-SBERT` (`8B`) | `15.1` | `0.066` | `75.6%` | `24.4%` | `0.306` |
| `DINOv3 + Vi-SBERT` (`2B`) | `17.4` | `0.058` | `85.6%` | `14.4%` | `0.186` |
| `jina-clip-v2` LoRA | `48.9` | `0.020` | `99.89%` | `0.11%` | `0.001` |
| `mSigLIP` | `108.2` | `0.009` | `99.99%` | `0.01%` | `0.000` |

In `DINOv3 + Vi-SBERT`, shared scaling leaves `14.4%` to `24.4%` off-diagonal mass, so temperature collapse does not explain its retrieval plateau. In `jina-clip-v2` and `mSigLIP`, shared scaling turns `P_G` into an identity matrix and removes relational supervision entirely.

## 3. Same-image mass trapping under `train_caption_to_use=all`

When `train_caption_to_use=all`, `ImageTextCollate` expands a batch of 128 images across all captions per image (`~4.54` captions/image, producing `N ≈ 580` rows). Every image appears ~5 times verbatim in `cost_matrix = 1 - U @ V.T`.

Two structural distortions result inside `BatchLevelEntropicOTLoss`:

1. **Mass trapping on same-image positives.** Sibling captions of the same image receive near-diagonal similarity in both `cross_modality` (`G_ii = 1.0`) and `cross_only` (`cos(T_p, I) ≈ 0.45`). A large share of non-diagonal `P_G` mass lands inside the 5x5 same-image positive block, which `SigLipLoss` already supervises through `image_ids`, leaving less supervision for inter-image negatives.
2. **Row-variation contradiction.** Because all ~5 rows of image `k` in `cost_matrix` are identical, Sinkhorn forces identical rows in the transport plan `T`. In contrast, `P_G` varies across those ~5 rows because their caption embeddings differ (`same_img_row_L1 > 0`). Minimizing `GKL(T || P_G)` therefore carries an irreducible floor.

Measured over 30 expanded `128`-image batches (`N ≈ 580` rows):

| Graph (`tG`) | Teacher | Self (diag) | Same-image siblings | Other images | Share of off-diag trapped | `H / log(N)` | Same-image row L1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `cross_modality` (`0.10`) | `2B` | `9.5%` | `17.1%` | `73.4%` | `18.9%` | `0.845` | `0.191` |
| `cross_modality` (`0.10`) | `8B` | `19.8%` | `22.0%` | `58.2%` | `27.4%` | `0.742` | `0.330` |
| `cross_modality` (`0.05`) | `2B` | `44.5%` | `40.2%` | `15.3%` | `72.4%` | `0.342` | `0.595` |
| `cross_modality` (`0.05`) | `8B` | `69.8%` | `26.1%` | `4.1%` | `86.4%` | `0.184` | `0.992` |
| `cross_only` (`0.05`) | `2B` | `9.0%` | `28.5%` | `62.5%` | `31.3%` | `0.686` | `0.279` |
| `cross_only` (`0.05`) | `8B` | `12.3%` | `39.5%` | `48.2%` | `45.0%` | `0.590` | `0.261` |
| `cross_only` (`0.10`) | `2B` | `2.0%` | `7.1%` | `90.9%` | `7.3%` | `0.939` | `0.147` |
| `cross_only` (`0.10`) | `8B` | `3.2%` | `11.0%` | `85.7%` | `11.4%` | `0.915` | `0.159` |

At `cross_modality (tG = 0.05)` with `8B` (close to the learned scale of `DINOv3 + Vi-SBERT`), `86.4%` of off-diagonal mass is trapped inside the 5x5 same-image blocks and only `4.1%` of total `P_G` mass reaches other images.

## 4. Teacher disagreement and batch-sampling comparison

Across all 9,088 unique training images (1 random caption per image), global top-10 other-image neighbor overlap between `2B` and `8B` is moderate to low:

| Global similarity matrix (9,088 images) | Top-5 overlap | Top-10 overlap |
|---|---:|---:|
| `G_ii` | `0.483` | `0.506` |
| `G_tt` | `0.473` | `0.497` |
| `G_it` | `0.372` | `0.415` |
| `cross_modality` | `0.500` | `0.531` |
| `cross_only` | `0.379` | `0.419` |

To test whether hard-negative batch mining increases the training-signal gap between `8B` and `2B`, we compared three unique-image (`train_caption_to_use=random`) batch samplers over 30 batches each:

- `rand_128`: 128 uniform random unique images.
- `rand_512`: 512 uniform random unique images (comparable in pair count to `all` at 128 images, with zero duplicate images).
- `knn_16x8`: 16 random anchor images plus their 7 nearest `8B` `cross_only` neighbors (128 unique images total).

| Graph (`tG`) | Sampler | `self_8B` | `other_8B` | `H / log(N)` | `KL_full(8B \|\| 2B)` | `KL_other(8B \|\| 2B)` | In-batch top-10 overlap | `knn_16x8 / rand_128` KL ratio |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `cross_modality` (`0.10`) | `rand_128` | `59.5%` | `40.5%` | `0.509` | `0.1500` | `0.0541` | `0.697` | — |
| `cross_modality` (`0.10`) | `rand_512` | `29.0%` | `71.0%` | `0.765` | `0.1367` | `0.0548` | `0.636` | — |
| `cross_modality` (`0.10`) | `knn_16x8` | `51.0%` | `49.0%` | `0.540` | `0.1445` | `0.0645` | `0.815` | `0.96x` full / `1.19x` other |
| `cross_only` (`0.05`) | `rand_128` | `48.7%` | `51.3%` | `0.496` | `0.2908` | `0.2483` | `0.635` | — |
| `cross_only` (`0.05`) | `rand_512` | `29.2%` | `70.8%` | `0.639` | `0.3345` | `0.2654` | `0.559` | — |
| `cross_only` (`0.05`) | `knn_16x8` | `36.8%` | `63.2%` | `0.462` | `0.2835` | `0.2583` | `0.776` | `0.97x` full / `1.04x` other |
| `cross_only` (`0.10`) | `rand_128` | `14.3%` | `85.7%` | `0.886` | `0.0901` | `0.0625` | `0.635` | — |
| `cross_only` (`0.10`) | `rand_512` | `4.6%` | `95.4%` | `0.942` | `0.0748` | `0.0633` | `0.559` | — |
| `cross_only` (`0.10`) | `knn_16x8` | `12.9%` | `87.1%` | `0.824` | `0.0967` | `0.0798` | `0.776` | `1.07x` full / `1.28x` other |

`knn_16x8` does not increase `KL(8B || 2B)` (`0.96x` to `1.07x` full, `1.04x` to `1.28x` other-only) and raises in-batch top-10 agreement from `0.635` to `0.776`, because both teachers readily identify the same 7 cluster-mates among 16 distant anchors. Uniform `rand_512` with `cross_only (tG = 0.05)` achieves the largest teacher divergence (`KL_full = 0.3345`, `KL_other = 0.2654`), the lowest overlap (`0.559`), and `70.8%` inter-image mass without custom batch sampling.
