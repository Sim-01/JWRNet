# JWRNet

**Physics-Informed Self-Supervised Joint Wavelet–Reflectivity Learning for Sparse Spike Deconvolution**

JWRNet estimates sparse reflectivity and a parametric seismic wavelet from observed seismic data. Each reconstruction block consists of a proximal reflectivity update and a damped Gauss–Newton frequency update. The original network uses nine blocks and 27 learned stage scalars. This repository includes the revised experiments, data subsets and checkpoints associated with the manuscript.

## Installation

Use Python 3.12. The main reproduction scripts run on CPU.

```bash
python -m venv .venv
# Windows PowerShell
# .venv\Scripts\Activate.ps1
# Linux/macOS
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

For GPU training, install the PyTorch 2.5.1 CUDA build suitable for the local driver or use `environment-cuda.yml`. GPU training is not required to evaluate the released checkpoints.

## Reproduce the main tables

Run these commands from the repository root:

| Manuscript section | Command | Output directory |
|---|---|---|
| Table 1: controlled stationary and time-varying tests | `python reproduce_table1.py` | `outputs/table1/` |
| Table 2: Marmousi2 comparison | `python reproduce_table2.py` | `outputs/marmousi2/` |
| Table 3: paired SSL-BD comparison | `python reproduce_table3.py` | `outputs/table3/` |
| Table 4: coupling and stage-parameter ablation | `python reproduce_ablation.py` | `outputs/marmousi2/` |
| Processing workflow (no field data needed) | `python reproduce_processing_demo.py` | `outputs/processing_demo/` |

The original submission's tables were renumbered after adding the SSL-BD comparison. The ablation now appears in Table 4 and is evaluated together with Table 2; running both commands is optional.

For Table 1, the six mode-specific checkpoints in `checkpoints/controlled_reproduced/` were regenerated using the documented alternating-trace training protocol, since the initial release contained only the stationary seed-1703 checkpoint. Their mean JWRNet metrics agree with the reported values at the manuscript precision. To repeat training instead of loading them:

```bash
python reproduce_table1.py --retrain --epochs 80 --out outputs/table1_retrained
```

For Table 2, the evaluation uses seeds 20260731–20260733 and the fixed +1500 JWRNet checkpoints and extended validation-selected LISTA checkpoints in `artifacts/`. The script generates Table 2, the ablation, and the Marmousi2 example figure, and checks the numerical results against the reference CSVs.

For Table 3, the script evaluates the released SSL-BD checkpoint on CPU and independently rescores its saved GPU outputs. It also evaluates JWRNet using the same seed and observations. The SSL-BD implementation is an independent reproduction of Yin et al. (2024), not the authors' implementation. A difference in the legacy top-k F1 for tied zero amplitudes is documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). To repeat the 10,000-update SSL-BD training:

```bash
python experiments/revision/sslbd_fair_marmousi.py --scope test --mode mean_output --init centered_output --seed 20260731 --steps 10000 --device cuda --log-every 100 --eval-every 500 --out outputs/sslbd_training
```

Use `--device cpu` if CUDA is unavailable; full training on CPU can be slow. The reference comparison uses the final update, not a ground-truth-selected intermediate checkpoint.

## Processing a seismic section

`reproduce_processing_demo.py` uses the held-out Marmousi2 reflectivity, convolves it with a 35-Hz Ricker wavelet and adds 25-dB noise to create a continuous section. It then applies the same field processing sequence:

- 256-sample windows, 128-sample hop, last-window coverage and short-section padding.
- Per-trace peak normalization, a shared observation-selected initial frequency, original amplitude restoration and positive Hann overlap-add.
- Native waveform fit using a single least-squares gain.
- Common whole-section Ormsby reconvolution (nominal grid corners 10/25/130/160 Hz, equivalent to 0.02/0.05/0.26/0.32 cycles/sample), followed by RMS matching for display.
- Hann-tapered RMS spectra, power-weighted centroid, central 90% energy bandwidth and high-frequency power fraction.

The script produces arrays, the window-level frequencies, summary CSVs and figures. For a locally authorized section, supply a NumPy array in samples-by-traces order:

```bash
python reproduce_processing_demo.py --input local_data/section.npy --out outputs/my_section
```

For an NPZ with several arrays, also supply `--array-key`. Frequencies are reported on the model's nominal 2-ms grid and in cycles/sample. Conversion to physical Hz requires the acquisition sampling interval. The native data-fit metric does not establish field reflectivity accuracy. No field seismic arrays are distributed.

## Supplementary evaluations

```bash
python experiments/revision/independent_validation.py --cached-data
python experiments/revision/summarize_independent_validation.py
python experiments/revision/wavelet_diagnostic.py
python experiments/revision/phase_replay.py
python experiments/revision/sparsity_replay.py
python experiments/revision/initialization_diagnostic.py
```

The first two commands cover the five held-out sections and four frequency/noise conditions. The following three cover the wavelet mismatch, phase and threshold diagnostics. The last reproduces the frequency-bank and endpoint sensitivity (Table S5, Fig. S8). They use supplied data and frozen checkpoints. On a CPU, the full wavelet and independent-validation sweeps can take several minutes.

The archived training and transfer curves (Fig. S3) can be redrawn without retraining:

```bash
python experiments/revision/render_e5_diagnostics.py outputs/training_diagnostics
```

Optional field diagnostics accept an authorized four-array NPZ via the environment variable `JWRNET_FIELD_NPZ` (default: `local_data/field_sections.npz`); append the argument `field` to the three wavelet/phase/sparsity scripts. Arrays must be named `Kumano`, `Lu203`, `Lulia` and `TP`. Field retraining and figure generation additionally require the local observations and private SSL-BD output archive. The archive replay entry point is `experiments/revision/preview_sslbd_field.py --archive PATH_TO_ARCHIVE.zip`; provide original field arrays in `local_data/` or set `JWRNET_FIELD_DIR`. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for file conventions.

## Training

Recreate the +1500-epoch warm-start training for one seed:

```bash
python experiments/revision/long_marmousi_training.py --seed 20260731 --epochs 1500
```

Repeat with seeds 20260732 and 20260733. The experiment starts from the original Marmousi2 checkpoint and restarts Adam, as the initial optimizer state is not available. Extended LISTA checkpoints can be trained with `python experiments/revision/extend_lista_fair.py --freq 35 --epochs 200` (frequencies 30, 35, 40, 50, 55, 60 Hz). New outputs are separate from the supplied checkpoints.

## Repository contents

- `src/jwrnet/`: operator, model, metric and inference implementation.
- `data/`: controlled data and Marmousi2 reflectivity subset.
- `checkpoints/`: original, reproduced controlled and SSL-BD checkpoints.
- `artifacts/`: extended checkpoints, training records, independent reflectivity and source attribution.
- `experiments/`: original examples and revised experiment implementations.
- `results/reference/`: reported and archived numerical results.
- `results/verification/`: numerical replay records.

The original examples remain for reference; use the root-level reproduction commands for the revised manuscript. In Spyder, set the working directory to the repository root, open a root-level reproduction script and run it. No hard-coded drive paths are required.

## Data and license

The code is distributed under the MIT License. Third-party data are governed by their original terms; see [DATA_NOTICE.md](DATA_NOTICE.md) and the upstream AGL Elastic Marmousi attribution and license in `artifacts/independent_validation/`. Field seismic data are not redistributed. Citation information is in `CITATION.cff`.
