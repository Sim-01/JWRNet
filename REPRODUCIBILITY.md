# Reproducibility notes

## Main benchmarks

The supplied results are separated into reported reference values
(`results/reference/`) and replay records (`results/verification/`).
Running a reproduction script writes new files under `outputs/` rather than
modifying these references.

- **Table 1.** The six controlled checkpoints were regenerated using the
  original documented settings: seeds 1701–1703, one mode per experiment,
  alternating trace training/validation, Adam (0.003), up to 80 epochs, gradient
  clipping at 5 and validation-based stopping. The original released
  stationary seed-1703 weights are retained separately. The regenerated seed-1703
  parameters agree with that checkpoint to within 9e-6. The regenerated
  stationary and endpoint mean metrics round to the original Table 1 JWRNet
  values. The original ISTA baseline generated its observations in double
  precision, while the learned and joint-stage methods use the archived
  single-precision controlled benchmark. Table 1 replay outputs explicitly
  retain the extra frozen-stationary sensitivity row.
- **Tables 2 and 4.** The original revised mean results are backed by per-seed
  CSVs and selected checkpoints. The CPU replay agrees with both reference
  mean CSVs, including all columns. Window order, test partition and gain
  alignment match the manuscript.
- **Table 3.** The 10,000-update SSL-BD training history, paired synthetic
  predictions and inference checkpoint are included. The inference checkpoint
  contains the original two network state dictionaries, excluding the training
  optimizer state. The default replay scores the archived arrays and evaluates
  the checkpoint on CPU. Small CPU/GPU numerical differences are expected.

## Legacy F1 and tied amplitudes

The manuscript's support-recovery F1 uses the largest K estimated magnitudes,
where K is the number of reference samples above the stated threshold, with
one-to-one matching within one sample. The original implementation uses
`numpy.argpartition`, whose ordering among equal magnitudes is unspecified.
When a thresholded estimate has fewer than K nonzero samples, zero-valued
samples are selected to fill the remaining positions, and the F1 may vary with
the tie ordering.

For the archived SSL-BD Marmousi2 output, 233 of the 960 trace-windows with
reference events have fewer than K nonzero estimates. Rescoring the exact
archived prediction in the CPU environment gives F1 = 0.3825507, while the
original GPU history reports 0.3889854. The corresponding CPU checkpoint
replay gives 0.3825908. The other four Table 3 metrics from the archived
arrays agree with the original log within the numerical tolerance.
The Table 1 ISTA F1 for the time-varying case also differs slightly
(0.2505768 in this replay, 0.2515 reported); zero-amplitude ties apply to
this sparse solution as well. These discrepancies are recorded in the
comparison CSVs, not silently replaced by the historical values.
The original metric is retained for compatibility with the reported tables.
The CPU environment below fixes the version used for the replay.

## Configurations and data

- Core input convention: samples by traces, nominal 2-ms model grid.
- Controlled: 64 traces selected at original indices 3, 7, ..., 255;
  256 samples, 25-dB noise. Endpoint truth:
  `50 - 30*u + 5*sin(2*pi*u)`, with noise seed offset by 1000.
- Marmousi2: 1536 samples × 512 traces; six 256-sample blocks.
  Training, validation and test traces are 0–255, 256–319 and 320–511.
  The synthetic forward operator is a peak-normalized 35-Hz Ricker;
  observations use 25-dB Gaussian noise.
- Independent data: two spatially disjoint Marmousi2 flanks and three
  generated reflectivity models; see
  `artifacts/independent_validation/data_provenance.csv`.
  The cached arrays are checked against their SHA256 hashes. The full AGL
  Elastic Marmousi SEG-Y data are not needed for the cached evaluations.
- Field observations are excluded from this release. The optional
  field-archive script accepts locally authorized source files:
  `kumano2_608x400.dat` (float32, reshape 608×400 then transpose),
  `Lu203_960x1664.mat` (key Lu203),
  `lulia_592x400.dat` (float32, reshape 592×400 then transpose),
  `tp_352x240.dat` (float32, reshape 352×240 then transpose).
  The private SSL-BD archive is expected to have a
  `gpu_field_final/<survey>/results.npz` and `history.csv` for each survey.
  To reproduce the processing algorithms without those arrays, use
  `reproduce_processing_demo.py`.

## CPU replay environment

The main replay was checked with Python 3.12, PyTorch 2.5.1+cpu,
NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8.
The main scripts do not require an NVIDIA GPU. Repeating the original
SSL-BD training with another device may produce different parameters.
The scripts preserve the archived metrics and checkpoint provenance
so discrepancies can be compared directly.
