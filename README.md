<p align="center">
  <img src="docs/assets/hero.png" alt="DeepSeti: a drifting narrowband signal injected into a real Green Bank Telescope spectrogram, and the reconstruction-error map that isolates it" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ParthShringarpure09/deepseti/actions/workflows/ci.yml"><img src="https://github.com/ParthShringarpure09/deepseti/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/tests-184%20passing-2ea44f" alt="184 tests passing">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license">
</p>

# DeepSeti

**Self-supervised anomaly detection for radio technosignature searches.**

Can a model that has only ever seen *ordinary* radio-telescope data spot a signal it was never taught to look for? DeepSeti trains reconstruction models on real [Breakthrough Listen](https://breakthroughinitiatives.org/initiative/1) Green Bank Telescope spectrograms, then scores how badly each model reconstructs a frame. Artificial-looking signals (drifting narrowband carriers, bursts, intermittent tones) are hard to reconstruct, so they stand out.

Synthetic technosignatures are injected **only for evaluation**, never for training.

## Highlights

- **End-to-end research pipeline**: archive audit → leakage-safe splits → HDF5 extraction → preprocessing → three anomaly detectors → injection benchmark → statistical evaluation.
- **Three model families, one protocol**: a PCA baseline, a convolutional autoencoder and a Vision Transformer masked autoencoder (ViT-MAE), all built in PyTorch and scored the same way.
- **Best result:** the ConvAE reaches **AUROC 0.696** on the held-out benchmark and **0.94** at SNR 10. On the larger Fine V2 benchmark, the PCA baseline reaches **0.995** at SNR 10.
- **Scale-up data engineering**: a frozen 90-cadence dataset drawn from the Breakthrough Listen archive (~8 TiB of source files). HTTP range reads pull only the needed slabs, about 26 GB in total, into **18,900 frames**.
- **Rigorous by design**: splits are made by observation, so no target or session crosses splits. Configs are pre-declared, artefacts carry checksums, runs regenerate deterministically, and the final test split is locked.
- **Engineered, not just notebooks**: an installable `src/` package, 20+ CLI scripts, YAML experiment configs, checkpoint/RNG resume, and **184 unit tests** in CI.

## How it works

```mermaid
flowchart LR
    A["Breakthrough Listen<br/>GBT archive"] --> B["Audit + observation-level<br/>train / val / test split"]
    B --> C["HDF5 slab extraction<br/>(HTTP range reads)"]
    C --> D["Frames 16 x 4096<br/>log10 + median/MAD norm"]
    D --> E["Train on normal data only<br/>PCA · ConvAE · ViT-MAE"]
    E --> F["Anomaly score =<br/>top 0.2% reconstruction error"]
    G["Synthetic injections<br/>6 morphologies x 5 SNRs"] -.->|evaluation only| F
    F --> H["AUROC / AUPRC<br/>by SNR, morphology, drift"]
```

Each frame covers 16 time integrations × 4,096 fine-resolution frequency channels (~2.8 Hz per channel). The anomaly score is the mean of the largest 0.2% of per-pixel squared reconstruction errors. A narrowband signal touches only a few pixels, so a whole-frame average would dilute it.

## Results

### Held-out V1 benchmark: 700 clean/injected pairs

| Model | AUROC | AUPRC | AUROC @ SNR 10 |
|---|---:|---:|---:|
| PCA (64 components) | 0.677 | 0.644 | 0.900 |
| **Convolutional autoencoder (V3)** | **0.696** | **0.671** | **0.940** |
| ViT masked autoencoder | 0.579 | 0.550 | 0.743 |

<p align="center"><img src="docs/assets/model_comparison.png" width="80%" alt="AUROC and AUPRC for PCA, ConvAE and ViT-MAE"></p>

<p align="center"><img src="docs/assets/auroc_vs_snr.png" width="80%" alt="AUROC versus injected SNR for the three models"></p>

<p align="center"><img src="docs/assets/auroc_by_morphology.png" width="90%" alt="AUROC by signal morphology for each model"></p>

**What this shows**

- Every model is near chance below SNR ≈ 2, and detection climbs steeply above it. Faint signals are the real challenge.
- The ConvAE wins overall and is strongest on drifting signals (linear 0.74, nonlinear 0.72). Those are the morphologies a real transmitter on a rotating planet would produce.
- **The ViT-MAE underperformed the simpler baselines.** Larger data (4,080 frames) and higher-resolution patches lifted it only to AUROC 0.616 on the validation benchmark. Masked patch reconstruction seems to learn the noise floor well enough to reconstruct thin signals too. I report this as a finding rather than tuning it away on the test set.

### Fine V2 benchmark: 1,200 pairs, 15,120 training frames

PCA trained on the full frozen Fine V2 training split reaches **AUROC 0.696 (95% grouped-bootstrap CI 0.687–0.705)**, with **0.957 at SNR 5** and **0.995 at SNR 10**.

<p align="center"><img src="docs/assets/fine_v2_pca_auroc_vs_snr.png" width="80%" alt="Fine V2 PCA AUROC versus SNR"></p>

A real example: the ConvAE localises an SNR-5 drifting carrier in a Green Bank frame.

<p align="center"><img src="results/figures/convae_linear_drift_localisation_snr5.png" width="80%" alt="ConvAE reconstruction and error map localising an injected linear-drift signal"></p>

Full tables, every ViT-MAE variant and the per-drift-rate breakdowns are in [`docs/RESULTS.md`](docs/RESULTS.md). The method is in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Data

| | V1 (development) | Fine V2 (scale-up) |
|---|---|---|
| Source | Breakthrough Listen GBT, L-band | Breakthrough Listen GBT Fine HDF5, S-band (1.7–2.9 GHz) |
| Split unit | observation | cadence group: no ON-target or session in two splits |
| Train / val / test | 6 obs. / held-out / held-out | 60 / 15 / 15 cadences |
| Frames | 816 train | 15,120 train · 3,780 val · test locked |
| Benchmark | 700 pairs, 6 morphologies × 5 SNRs | 1,200 pairs, balanced SNR and drift rate, audited |

Raw data is public but large, so it isn't stored in git. Scripts download and rebuild everything from the frozen manifests in `configs/data/`.

## Quick start

```bash
git clone https://github.com/ParthShringarpure09/deepseti.git
cd deepseti
uv sync                      # Python 3.12, locked dependencies
uv run pytest -q             # 184 tests, no data needed

# Rebuild the README figures from committed results
uv run python scripts/make_readme_figures.py
```

Reproducing the experiments (downloads public Breakthrough Listen data):

```bash
uv run python scripts/extract_fine_v2.py --split train         # Fine V2 frames (resumable)
uv run python scripts/extract_fine_v2.py --split validation
uv run python scripts/build_fine_v2_validation_benchmark.py     # injection benchmark
uv run python scripts/run_fine_v2_pca_baseline.py               # PCA baseline
uv run python scripts/run_fine_v2_convae_experiment.py          # ConvAE (CUDA)
uv run python scripts/train_vit_mae_fine_v2.py --config configs/experiments/vit_mae_fine_v2.yaml
```

Runs on CUDA, Apple Silicon (MPS) or CPU; `scripts/check_device.py` reports what it finds. The extractor refuses `--split test` on purpose: the final test split stays locked until a single, final evaluation.

## Repository layout

```text
src/deepseti/
  data/            archive access, manifests, HTTP range-read extraction
  preprocessing/   frame slicing and log/median-MAD normalisation
  injection/       synthetic signal generators + benchmark builder
  models/          PCA, ConvAE (V1–V3), ViT-MAE, SSL encoder
  training/        epoch loops, datasets, VICReg objective
  evaluation/      scoring, AUROC/AUPRC, grouped bootstrap CIs, preflight checks
scripts/           reproducible CLI entry points for every stage
configs/           frozen data manifests and experiment YAMLs
notebooks/         exploration and analysis, numbered in project order
results/           metrics JSON, data audits, benchmark figures
tests/             184 pytest unit and integration tests
docs/              methodology, detailed results, figures
```

<details>
<summary><b>Notebook guide</b></summary>

| # | Notebook | Purpose |
|---|---|---|
| 01 | `explore_voyager` | First look at Breakthrough Listen data (Voyager 1 carrier) |
| 02 | `preprocess_hip70016` | Frame slicing and normalisation |
| 03 | `dataset_manifest` | Observation-level split validation |
| 04 | `synthetic_injections` | The six signal morphologies |
| 05 | `pca_baseline` | PCA detector, score selection, held-out test |
| 06 | `conv_autoencoder` | ConvAE V1–V3, localisation figure |
| 07 | `baseline_comparison` | PCA vs ConvAE |
| 08 | `vit_mae` | ViT-MAE implementation and training |
| 09 | `vit_mae_anomaly_scoring` | ViT-MAE masked scoring and held-out test |
| 10 | `vit_mae_v2_large_evaluation` | ViT-MAE on 5× more data |

</details>

## Status and next steps

- [x] V1 benchmark: PCA, ConvAE and ViT-MAE trained and evaluated on held-out data
- [x] Fine V2 dataset frozen, extracted, quality-controlled and audited
- [x] Fine V2 PCA baseline with bootstrap confidence intervals
- [x] ConvAE and ViT-MAE Fine V2 runners built and tested
- [ ] Fine V2 ConvAE / ViT-MAE GPU runs
- [ ] Single final evaluation on the locked Fine V2 test split
- [ ] Rank real-data candidates and cross-check them against ON/OFF cadence logic
- [ ] Workshop paper (manuscript in preparation)

## Tech stack

Python 3.12 · PyTorch · NumPy / SciPy · scikit-learn · pandas · blimpy (radio-astronomy I/O) · h5py · matplotlib · pytest · ruff · uv · GitHub Actions

## Citation

```bibtex
@software{shringarpure_deepseti_2026,
  author = {Shringarpure, Parth},
  title  = {DeepSeti: Self-Supervised Anomaly Detection for Radio Technosignature Searches},
  year   = {2026},
  url    = {https://github.com/ParthShringarpure09/deepseti}
}
```

## Acknowledgements

Data from the [Breakthrough Listen Open Data Archive](http://seti.berkeley.edu/opendata), recorded at the Green Bank Telescope. Breakthrough Listen is managed by the Breakthrough Initiatives.

## License

[MIT](LICENSE) © 2026 Parth Shringarpure

---

**Parth Shringarpure** · MSc Computing Science, University of Glasgow · [GitHub](https://github.com/ParthShringarpure09)
