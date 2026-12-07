# Data notice

The MIT License in this repository applies to the source code and does not override third-party data terms.

- `data/controlled/diagnostic_dataset.npz` contains controlled synthetic arrays used for verification.
- `data/marmousi2/marmousi2_reflectivity_subset_512traces.npz` contains the time-domain reflectivity subset derived from AGL Elastic Marmousi.
- `artifacts/independent_validation/independent_reflectivity.npz` includes two additional spatially disjoint Marmousi2-derived reflectivity subsets and three procedural synthetic sections. The source attribution, derivation details, data hashes and CC BY 4.0 license accompany the arrays.
- `results/reference/SSLBD/Marmousi2/results.npz` contains the synthetic benchmark's saved predictions and generated observations.
- Field seismic sections are not included.

Marmousi2 attribution: Gary S. Martin, Robert Wiley and Kurt J. Marfurt, University of Houston, Copyright 2004 Allied Geophysical Laboratory. The AGL Elastic Marmousi model is released under the Creative Commons Attribution 4.0 International license. The derived arrays are calculated time-domain reflectivity subsets, not the original full model. See `artifacts/independent_validation/SOURCE_README` and `SOURCE_LICENSE` for the upstream statement and license. Users are responsible for complying with the terms of any locally supplied field data.
