# JWRNet

Official implementation accompanying:

**Physics-Informed Self-Supervised Joint Wavelet-Reflectivity Learning for Sparse Spike Deconvolution**

JWRNet performs joint seismic-wavelet and sparse-reflectivity estimation with a fixed-depth reconstruction network. Each block applies one proximal reflectivity update and one damped Gauss-Newton update of the wavelet peak frequency. The wavelet is constrained to a peak-normalized, zero-phase parametric Ricker family. Training uses the observed seismic section and does not require reflectivity labels or the true seismic wavelet.

## Contents

- `src/jwrnet/`: JWRNet, LISTA, wavelet operators, metrics, and field-data utilities.
- `experiments/`: quick verification, Marmousi2, LISTA tuning, ablation, and field-data entry points.
- `configs/`: experiment settings.
- `checkpoints/`: JWRNet and LISTA checkpoints used by the scripts.
- `data/`: controlled synthetic data and the Marmousi2 reflectivity subset.
- `results/`: archived CSV tables corresponding to the manuscript experiments.
- `paper/`: synchronized manuscript source and PDF, including the retained architecture figure.
- `tests/`: unit and smoke tests.

## Installation

### CPU or platform-default PyTorch

```bash
conda env create -f environment.yml
conda activate jwrnet
pip install -e .
```

### CUDA 12.4

```bash
conda env create -f environment-cuda.yml
conda activate jwrnet
pip install -e .
```

A pip installation is also supported:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

For tests:

```bash
pip install -r requirements-dev.txt
```

The manuscript experiments used Python 3.12, PyTorch 2.5.1, and CUDA 12.4. The bundled tests and evaluation examples also run on CPU.

## Quick verification

```bash
python experiments/run_quick_demo.py
pytest -q
```

## Marmousi2 experiments

Run one self-supervised JWRNet experiment:

```bash
python experiments/run_marmousi2.py --seed 20260731
```

Run the validation-tuned LISTA peak-frequency search:

```bash
python experiments/run_lista_tuning.py
```

Run the three-seed ablation:

```bash
python experiments/run_marmousi2_ablation.py
```

Outputs are written to `outputs/`, which is excluded from version control. Archived manuscript values are stored under `results/`.

## Field-section entry point

Field data are not redistributed. For a locally licensed NumPy array in `[samples, traces]` order:

```bash
python experiments/run_field_template.py section.npy \
  --sample-interval 0.002 \
  --output outputs/field_result.npz
```

The script applies 256-sample windows, 128-sample overlap, Hann-weighted fusion, frequency-bank initialization, and residual-driven peak-frequency updates. The sampling interval is configurable because physical frequency values depend on the time sampling of the input section.

## Data conventions

- Arrays use `[samples, traces]` unless a script states otherwise.
- The bundled Marmousi2 subset contains 512 traces.
- The benchmark uses the first 1536 samples and six non-overlapping 256-sample windows per trace.
- Traces 0-255, 256-319, and 320-511 are used for training, validation, and testing.
- A peak-normalized 35-Hz zero-phase Ricker wavelet and 25-dB Gaussian noise generate the benchmark observations.

See `data/README.md` and `DATA_NOTICE.md` before redistributing data files.

## Manuscript

```bash
cd paper
pdflatex -interaction=nonstopmode JWRNet_manuscript.tex
pdflatex -interaction=nonstopmode JWRNet_manuscript.tex
```

The checked-in `.bbl` allows compilation without rerunning BibTeX.

## License and citation

The source code is released under the MIT License. This license does not replace the terms of third-party datasets. Citation metadata are provided in `CITATION.cff`.
