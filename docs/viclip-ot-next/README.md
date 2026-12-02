# ViCLIP-OT follow-up experiments

This folder tracks the diagnostic analyses and controlled follow-up experiments on branch `minhnguyent546/exp/viclip-ot-next`. The work investigates why `ViCLIP-OT` and `ViSigLIP-OT` hit a retrieval ceiling on `UIT-OpenViIC`, why scaling the teacher from `Qwen3-VL-Embedding-2B` to `8B` produced flat gains, and how `SIGROT` behaves when applied to pretrained multilingual VLMs (`mSigLIP` and `jina-clip-v2` LoRA).

## Document map

| File | Contents |
|---|---|
| [01-teacher_graph_diagnostics.md](./01-teacher_graph_diagnostics.md) | Zero-shot teacher benchmarks (`2B` vs `8B`), teacher-graph block statistics, diagonal collapse under shared `logit_scale`, 5x5 same-image mass trapping, and batch-sampler analysis (`rand_128`, `rand_512`, `knn_16x8`). |
| [02-exp01_decoupled_temperature.md](./02-exp01_decoupled_temperature.md) | Experiment 01: decoupling `--sim_matrix_temperature` from pretrained VLM `logit_scale` on `mSigLIP` and `jina-clip-v2` LoRA. |
| [03-exp02_cross_only_graph.md](./03-exp02_cross_only_graph.md) | Experiment 02: symmetric cross-modal-only teacher graphs (`--sim_combine_method cross_only`) across `2B` and `8B` teachers on `mSigLIP`. |
| [04-exp03_unique_image_batching.md](./04-exp03_unique_image_batching.md) | Experiment 03: unique-image large batches (`train_caption_to_use=random`, `N=512`, `cross_only`, `tG=0.05`) testing `8B > 2B` scaling on `DINOv3 + Vi-SBERT`. |
| [artifacts_registry.md](./artifacts_registry.md) | Run registry mapping W&B IDs, best epochs, Git commits, Hugging Face artifact directories, and prebuilt wheel archives. |

## Shared protocol and pins

Every experiment in this folder uses the same dataset pin, resolution protocol, and evaluation rules so numbers stay directly comparable across runs.

| Setting | Value |
|---|---|
| Git branch | `minhnguyent546/exp/viclip-ot-next` |
| W&B project | `minhnguyent/viclip_ot_next` (historical baselines live in `minhnguyent/viclip_ot_test`) |
| Artifact repository | `minhnguyent546/ViCLIP-OT-next-artifacts` under `runs/<exp_group>/<timestamp>-<wandb_name>/` |
| Dataset pin | `minhnguyent546/viclip-ot-datasets` at commit `070d3c636602c6747c08941ec826b5f4262d95ba` (prior to `2c9ea993`, keeping `UIT-OpenViIC` row indices aligned with the precomputed `2B` and `8B` teacher `.pt` files) |
| `UIT-OpenViIC` split sizes | Train: 9,088 images / 41,238 captions. Val: 2,011 / 10,002. Test: 2,001 / 10,001. |
| Zero-shot OOD benchmark | `Crossmodal-3600` Vietnamese subset (`vi_test.json`, 3,600 images) |
| Resolution protocol | Controlled `224x224` (`train_crop_size=224`, `eval_resize_size=256`, `eval_crop_size=224`) |
| Checkpoint selection | Best `val/t2i_R@1` (`15` epochs for `all@128` pretrained VLMs; `60` / `120` epochs for `random@512` to match optimizer updates). Both `UIT-OpenViIC` Test and zero-shot `Crossmodal-3600` metrics are evaluated on that checkpoint. |
| Effective batch size | `128` images under `train_caption_to_use=all` (~580 expanded image-caption pairs per step), or `512` unique images under `train_caption_to_use=random` (`512` 1:1 pairs per step). |

## Summary of current findings

1. **Pretrained VLM degradation came from shared `logit_scale` collapse.** On `mSigLIP` (`scale ≈ 108`) and `jina-clip-v2` (`scale ≈ 49`), sharing the student `logit_scale` with `P_G = softmax(scale * G_cross)` puts 99.89% to 99.99% of prior mass on the diagonal. Decoupling the graph temperature to `tG = 0.1` eliminates the -2.24 pt `mSigLIP` collapse (`40.76 -> 43.62` Test t2i R@1). Against the matched 2-seed `mSigLIP` SigLIP-only control (`43.48 / 62.49` Test, `64.32 / 71.14` `Crossmodal-3600`), Exp 01 improves Val (`+0.57 / +0.68`) and modality gap (`1.070 -> 1.013` in-domain, `1.046 -> 0.962` on `Crossmodal-3600`), while Test retrieval stays nearly tied (`+0.14` t2i / `-0.23` i2t) and `Crossmodal-3600` is slightly lower (`-0.54` / `-0.79`).
2. **Fine-tuned VLMs already match or exceed the `8B` teacher on `UIT-OpenViIC`.** Zero-shot `Qwen3-VL-Embedding-8B` reaches `43.88 / 60.17` on `UIT-OpenViIC` Test (`+11.73 / +20.44` over `2B`). Fine-tuned `mSigLIP` (`43.83 / 62.31`) matches that level, and `jina-clip-v2` LoRA (`46.63 / 65.84`) exceeds it. In contrast, `DINOv3 + Vi-SBERT` (`38.96 / 58.36` under Exp 03) still sits ~5 points below `8B`.
3. **Removing intra-modal blocks improves geometry but does not separate `8B` from `2B` under `train_caption_to_use=all`.** Using `cross_only` (`tG = 0.05`) on `mSigLIP` lowers modality gap to `0.921` (`UIT-OpenViIC`) and `0.923` (`Crossmodal-3600`) and reaches `43.83` Test t2i R@1, but `8B` and `2B` stay within 0.15 points.
4. **Caption expansion (`train_caption_to_use=all`) traps teacher mass in same-image blocks.** Repeating each image across all ~4.54 captions in the same batch traps 27.4% to 86.4% of off-diagonal `P_G` mass on sibling captions of the same image and creates a structural mismatch against Sinkhorn rows.
5. **Unique-image large batches beat kNN hard-negative batching for separating `8B` from `2B`.** Offline batch diagnostics show `16x8` kNN batches fail to increase `KL(P_G^{8B} || P_G^{2B})` (`0.96x` to `1.07x` relative to random `N=128`) and raise top-10 neighbor overlap to 0.78 to 0.82. Switching to `train_caption_to_use=random` at `N=512` unique images raises `KL_full(8B || 2B)` to `0.3345`, raises other-image mass to `70.8%`, and lowers overlap to `0.559` without custom sampling code.
6. **Unique-image `random@512` unlocks `8B > 2B` scaling on `DINOv3 + Vi-SBERT` (seed 42).** With `cross_only (tG = 0.05)` and `120` epochs, `8B` reaches `38.96 / 58.36` on `UIT-OpenViIC` Test and `31.24 / 41.06` on `Crossmodal-3600`, beating `2B` (`38.00 / 57.01` Test, `30.35 / 40.50` OOD) by `+0.96 / +1.35` Test and `+0.89 / +0.56` OOD (gap `-0.084` / `-0.090`) and beating `SigLIP-only` (`34.37 / 49.50` Test) by `+4.59 / +8.86` Test. `2B` accounts for `+3.63` of the `+4.59` lift despite scoring below the student zero-shot, indicating a dominant regularization effect plus ~1 pt of teacher-quality scaling.

## Planned next runs

1. **`DINOv3 + Vi-SBERT` `random@512` second seed (`s43`, `8B` + `2B`).** Replicate the headline `+0.96` `8B > 2B` separation across two seeds before finalizing claims.
2. **`mSigLIP` `random@512` pair (`s42`, `8B` + `SigLIP-only`).** Complete the `mSigLIP` `random@512` comparison cleanly after the interrupted `8B` run (`h3m82l51`) hit `46.01` Val t2i at epoch 27.
3. **Matched `jina-clip-v2` SigLIP-only control (`s42`, then `s43` if needed) and same-pipeline `DINOv3 + Vi-SBERT` `all@128` `cross_only` control.** Settle whether `jina-clip-v2` Exp 01 gain holds against a matched control and compare `random@512` against `all@128` without cross-pipeline drift.
