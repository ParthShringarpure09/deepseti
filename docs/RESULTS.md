# Detailed results

All numbers come from committed result files or from the executed outputs of the numbered notebooks. Regenerate the summary figures with `uv run python scripts/make_readme_figures.py`.

**Protocol for every model:** train on normal real frames only. Pick checkpoints by clean validation reconstruction loss and the scoring rule (top-error fraction) on the validation benchmark. Then evaluate once on the held-out benchmark. The anomaly score is the mean of the top-fraction per-pixel squared reconstruction errors in a frame. Each benchmark item is a (clean, injected) pair built from the same base frame.

Metrics:

- **AUROC / AUPRC**: clean frames are negatives, injected frames are positives.
- **Paired win rate**: the share of pairs where the injected frame scores higher than its own clean frame.

---

## 1. V1 held-out benchmark (700 pairs)

Source: [`results/metrics/v1_benchmark_summary.json`](../results/metrics/v1_benchmark_summary.json)

| Model | Config | AUROC | AUPRC |
|---|---|---:|---:|
| PCA | 64 components, top 0.2% | 0.677 | 0.644 |
| ConvAE V3 | top 0.025% (frozen on validation) | **0.696** | **0.671** |
| ViT-MAE V1 | patch 4×64, mask 0.75, epoch 125, top 0.2% | 0.579 | 0.550 |

### AUROC by injected SNR

| SNR | PCA | ConvAE | ViT-MAE |
|---:|---:|---:|---:|
| 0.5 | 0.506 | 0.502 | 0.501 |
| 1 | 0.545 | 0.530 | 0.506 |
| 2 | 0.627 | 0.620 | 0.525 |
| 5 | 0.793 | **0.859** | 0.619 |
| 10 | 0.900 | **0.940** | 0.743 |

### AUROC by morphology

| Morphology | PCA | ConvAE | ViT-MAE |
|---|---:|---:|---:|
| Burst | **0.723** | 0.693 | 0.602 |
| Intermittent | 0.581 | **0.619** | 0.524 |
| Linear drift | 0.661 | **0.738** | 0.570 |
| Multiple carriers | **0.699** | 0.679 | 0.598 |
| Nonlinear drift | 0.656 | **0.719** | 0.560 |
| Stationary narrowband | **0.697** | 0.681 | 0.600 |

### Scoring ablation (PCA, validation)

Whole-frame mean error gives AUROC 0.560. The top 0.2% of errors gives 0.646. A narrowband signal occupies about 0.02% of a 65,536-pixel frame, so averaging over the whole frame drowns it. This finding set the scoring rule for every model.

---

## 2. ViT-MAE variants (validation benchmark, 700 pairs)

| Variant | Train frames | Patch | Mask | AUROC | AUPRC | Paired win rate |
|---|---:|---|---:|---:|---:|---:|
| V1 (held-out test) | 816 | 4×64 | 0.75 | 0.579 | 0.550 | 0.746 |
| V2 high-res medium | 816 | 4×32 | 0.60 | 0.612 | 0.567 | 0.834 |
| V2 large data | 4,080 | 4×32 | 0.60 | 0.616 | 0.568 | 0.856 |

The paired win rate is high (86%): the ViT-MAE nearly always scores an injected frame above its own clean twin. But scores vary so much *between* frames that the global ranking (AUROC) stays weak. A per-frame or per-observation normalisation of the score is the obvious next step.

Sources: [`vit_mae_dev_test_summary.json`](../results/metrics/vit_mae_dev_test_summary.json), [`vit_mae_v2_highres_medium.json`](../results/metrics/vit_mae_v2_highres_medium.json), [`vit_mae_v2_large_data.json`](../results/metrics/vit_mae_v2_large_data.json)

---

## 3. Fine V2 validation benchmark: PCA baseline (1,200 pairs)

Source: [`results/benchmarks/fine_v2_pca_baseline_results.json`](../results/benchmarks/fine_v2_pca_baseline_results.json)

PCA was fit on all 15,120 Fine V2 training frames (64 components).

| Score | AUROC | 95% CI (grouped bootstrap) | AUPRC | Paired win rate |
|---|---:|---|---:|---:|
| Top 0.2% error | **0.696** | 0.687–0.705 | **0.744** | 0.718 |
| Whole-frame mean | 0.621 | 0.609–0.635 | 0.654 | 0.778 |

| Requested SNR | Top 0.2% AUROC | Mean AUROC |
|---:|---:|---:|
| 0.5 | 0.500 | 0.500 |
| 1 | 0.499 | 0.500 |
| 2 | 0.529 | 0.520 |
| 5 | **0.957** | 0.700 |
| 10 | **0.995** | 0.895 |

The benchmark audit ([`fine_v2_validation_benchmark_audit.json`](../results/benchmarks/fine_v2_validation_benchmark_audit.json)) checks the following, and every check passes:

- SNR and drift-rate balance, and drift-sign balance.
- No injected track crosses a frame boundary.
- Changes outside the injection mask are negligible.
- Clean frames, injected frames and metadata regenerate bit-identically.
- Configs and outputs carry SHA-256 checksums.

---

## 4. Pending

- Fine V2 ConvAE and ViT-MAE GPU runs. The runners, configs and preflight checks are already committed and tested.
- One final evaluation on the locked Fine V2 test split, after every model choice is frozen.
