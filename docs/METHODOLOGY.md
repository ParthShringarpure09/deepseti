# Methodology

## Research question

Can a model trained **only on ordinary radio observations** flag previously unseen, technosignature-like signals as anomalies, without ever seeing a synthetic technosignature during training?

## Guiding rules

1. **Normal-only training.** Models only ever see real telescope frames. Synthetic signals are used for validation and testing only.
2. **No leakage.** Splits are made at the observation level for V1 and at the cadence-group level for Fine V2. No ON target, observing session or cadence appears in two splits.
3. **Pre-declared choices.** The architecture, hyperparameters and scoring rule are fixed in YAML before evaluation. Checkpoints are selected on clean validation loss, never on benchmark performance.
4. **One final test.** The Fine V2 test split is locked: the extractor refuses `--split test` unconditionally.
5. **Verifiable artefacts.** Manifests, configs and generated datasets carry checksums, and benchmark generation is deterministic.

## Data

### V1 (development)

Breakthrough Listen Green Bank Telescope observations in L-band, used to develop the pipeline. Splits are made by observation. The training set has 6 observations and 816 frames. The manifest is in `configs/data/observations.csv`.

### Fine V2 (scale-up)

- **Source:** the Breakthrough Listen Open Data Archive, filtered to GBT Fine-resolution HDF5 products in S-band (1.7–2.9 GHz). The 2300–2360 MHz satellite-radio band is excluded. See `results/data_audit/bl_fine_sband_summary.json`.
- **Split:** 120 independent cadence groups → 60 train / 15 validation / 15 test cadences. Group allocation is seeded and stratified. Cross-split ON-target, session and group overlap are all zero. See `results/data_audit/fine_v2_split_summary.json`.
- **Extraction:**
  - The selected files total ~8 TiB. HTTP range reads fetch only pre-planned frequency slabs, in parallel (3.9× faster than serial), and the extractor resumes after interruption.
  - Train: 360 scans → 15,120 frames, 20.7 GB transferred.
  - Validation: 90 scans → 3,780 frames.
  - See `results/data_audit/fine_v2_*_extraction_summary.json`.
- **Header verification:** the channel width (2.79 Hz) and integration time (18.25 s) of every file are checked before any frame is extracted.

### Preprocessing

Frames are 16 time integrations × 4,096 frequency channels. Each is transformed with `log10`, then normalised by its own median and MAD, which is robust to strong RFI spikes.

## Synthetic injection benchmark

Generators are in `src/deepseti/injection/signals.py`. Signal power is set relative to each frame's robust noise level (1.4826 × MAD), so SNR has the same meaning across frames.

| Morphology | Physical analogue |
|---|---|
| Stationary narrowband | a carrier with no relative acceleration |
| Linear drift | a carrier Doppler-shifted by planetary rotation or orbit |
| Nonlinear drift | changing acceleration |
| Intermittent | a pulsed or keyed transmitter |
| Multiple carriers | a multi-tone transmitter |
| Burst | a short broadband transient |

SNR levels are 0.5, 1, 2, 5 and 10. Fine V2 also balances absolute drift rates (0.05–10 Hz/s) and drift sign.

## Models

| Model | Description |
|---|---|
| **PCA** | Linear reconstruction from the top 64 principal components. A strong, honest baseline. |
| **ConvAE V3** | A convolutional encoder/decoder that downsamples frequency first to keep temporal structure (latent 128 × 2 × 256), trained with an MSE loss. |
| **ViT-MAE** | A Vision Transformer masked autoencoder with rectangular patches (4 time × 32/64 frequency) and 60–75% masking. The encoder has 128-d (V1) or 256-d (Fine V2) embeddings. Scoring reconstructs masked patches and takes the top-fraction error. |
| **SSL CNN (VICReg)** | An exploratory self-supervised encoder with spectrogram-specific augmentations, kept for future representation-based scoring. |

## Scoring and metrics

- **Anomaly score:** the mean of the top 0.2% squared reconstruction errors per frame. This fraction was selected on validation, and the ConvAE froze 0.025%.
- **Metrics:**
  - AUROC and AUPRC
  - paired win rate (injected scores higher than its own clean frame)
  - breakdowns by SNR, morphology and drift rate
  - 95% grouped-bootstrap confidence intervals, resampled by cadence group so correlated frames aren't treated as independent

## Limitations

- The injections are idealised. Real technosignatures and RFI are messier.
- V1 results come from a small development set. The Fine V2 test split has not been evaluated yet, by design.
- Reconstruction error flags anything unusual, including novel RFI. Real candidates would still need ON/OFF cadence filtering.
