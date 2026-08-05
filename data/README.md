# Data

## Controlled synthetic data

`controlled/diagnostic_dataset.npz` contains sparse reflectivity, noisy observations, noise-free seismic data, reference operators, and wavelet parameters used in the controlled verification workflow.

## Marmousi2 subset

`marmousi2/marmousi2_reflectivity_subset_512traces.npz` contains the 512-trace reflectivity subset used to construct the Marmousi2 benchmark. The experiment scripts generate the 35-Hz zero-phase observations and 25-dB noise at runtime.

Stored arrays include the original and thresholded reflectivity, trace coordinates, time coordinates, sampling intervals, and threshold metadata. The experiments use the first 1536 samples and all 512 traces.

## Field data

Field seismic sections are not included. Expected input formats and dimensions are documented in `experiments/run_field_template.py`.

The repository license applies to code, not to third-party datasets. Review `DATA_NOTICE.md` before redistribution.
