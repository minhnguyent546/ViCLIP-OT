# ViCLIP-OT follow-up experiments

This folder tracks the diagnostic analyses and controlled follow-up experiments on branch `minhnguyent546/exp/viclip-ot-next`. The work investigates why `ViCLIP-OT` and `ViSigLIP-OT` hit a retrieval ceiling on `UIT-OpenViIC`, why scaling the teacher from `Qwen3-VL-Embedding-2B` to `8B` produced flat gains, and how `SIGROT` behaves when applied to pretrained multilingual VLMs (`mSigLIP` and `jina-clip-v2` LoRA).

## Document map

| File | Contents |
|---|---|
| [01-teacher_graph_diagnostics.md](./01-teacher_graph_diagnostics.md) | Zero-shot teacher benchmarks (`2B` vs `8B`), teacher-graph block statistics, diagonal collapse under shared `logit_scale`, 5x5 same-image mass trapping, and batch-sampler analysis (`rand_128`, `rand_512`, `knn_16x8`). |
| [02-exp01_decoupled_temperature.md](./02-exp01_decoupled_temperature.md) | Experiment 01: decoupling `--sim_matrix_temperature` from pretrained VLM `logit_scale` on `mSigLIP` and `jina-clip-v2` LoRA. |
| [03-exp02_cross_only_graph.md](./03-exp02_cross_only_graph.md) | Experiment 02: symmetric cross-modal-only teacher graphs (`--sim_combine_method cross_only`) across `2B` and `8B` teachers on `mSigLIP`. |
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
| Checkpoint selection | Best `val/t2i_R@1` over 15 epochs. Both `UIT-OpenViIC` Test and zero-shot `Crossmodal-3600` metrics are evaluated on that checkpoint. |
| Effective batch size | 128 images per optimizer step. Under `train_caption_to_use=all`, each image expands across all ~4.54 captions (~580 image-caption pairs per step). |

## Summary of current findings

1. **Pretrained VLM degradation came from shared `logit_scale` collapse.** On `mSigLIP` (`scale ≈ 108`) and `jina-clip-v2` (`scale ≈ 49`), sharing the student `logit_scale` with `P_G = softmax(scale * G_cross)` puts 99.89% to 99.99% of prior mass on the diagonal. Decoupling the graph temperature to `tG = 0.1` eliminates the -2.24 pt `mSigLIP` collapse (`40.76 -> 43.62` Test t2i R@1), beats the matched `mSigLIP` SigLIP-only baseline on both seeds (`+0.38` t2i / `+0.25` i2t), and cuts the `Crossmodal-3600` modality gap from `1.049` to `0.962`.
2. **Fine-tuned VLMs already match or exceed the `8B` teacher on `UIT-OpenViIC`.** Zero-shot `Qwen3-VL-Embedding-8B` reaches `43.88 / 60.17` on `UIT-OpenViIC` Test (`+11.73 / +20.44` over `2B`). Fine-tuned `mSigLIP` (`43.83 / 62.31`) matches that level, and `jina-clip-v2` LoRA (`46.63 / 65.84`) exceeds it. In contrast, `DINOv3 + Vi-SBERT` (`38.34 / 56.61`) still sits 5.5 points below `8B`.
3. **Removing intra-modal blocks improves geometry but does not separate `8B` from `2B` under `train_caption_to_use=all`.** Using `cross_only` (`tG = 0.05`) on `mSigLIP` lowers modality gap to `0.921` (`UIT-OpenViIC`) and `0.923` (`Crossmodal-3600`) and reaches `43.83` Test t2i R@1, but `8B` and `2B` stay within 0.15 points.
4. **Caption expansion (`train_caption_to_use=all`) traps teacher mass in same-image blocks.** Repeating each image across all ~4.54 captions in the same batch traps 27.4% to 86.4% of off-diagonal `P_G` mass on sibling captions of the same image and creates a structural mismatch against Sinkhorn rows.
5. **Unique-image large batches beat kNN hard-negative batching for separating `8B` from `2B`.** Offline batch diagnostics show `16x8` kNN batches fail to increase `KL(P_G^{8B} || P_G^{2B})` (`0.96x` to `1.07x` relative to random `N=128`) and raise top-10 neighbor overlap to 0.78 to 0.82. Switching to `train_caption_to_use=random` at `N=512` unique images raises `KL_full(8B || 2B)` to `0.3345`, raises other-image mass to `70.8%`, and lowers overlap to `0.559` without custom sampling code.

## Planned next runs

1. **Matched `jina-clip-v2` and `mSigLIP` SigLIP-only controls.** Run `jina-clip-v2` SigLIP-only (`s42`, `s43`) and `mSigLIP` SigLIP-only (`s43`) on the same GH200 pipeline with `Crossmodal-3600` evaluation to complete 2-seed matched comparisons for Experiment 01.
2. **Unique-image batching (`train_caption_to_use=random`, `N=512`, `cross_only`, `tG=0.05`).** Compare SigLIP-only, `2B`, and `8B` on `DINOv3 + Vi-SBERT` (where the `8B` teacher sits 5.5 points above the student) and on `mSigLIP`, matching total optimizer steps.
