# Frozen independent checkpoint validation protocol

Purpose: confirm the proposed +1250 to +1500 epoch range without selecting
new checkpoints on the original four field surveys or central Marmousi2.
No network parameter is trained or fine-tuned in this experiment.

- Frozen JWRNet checkpoints: +0, +1250, +1500, +2000, +5000 from each
  of the 20260731/32/33 training runs. Candidates are +1250 and +1500;
  the other three are reference controls, not further candidates.
- Actual Marmousi2 source: AGL Elastic Marmousi, CC BY 4.0. Reproduce
  the original acoustic impedance / 2-ms two-way-time nearest-bin transform
  from Vp and density. Two new disjoint regions, raw trace indices
  800–3350 and 10200–12750 inclusive at stride 10 (256 traces each).
  Central training/validation/test subset: 4240–9350. Verify reconstruction
  of the original central reference before testing. These are new regions
  of the same geological model, not independent surveys.
- Additional independent synthetic geology: three independently generated
  1536 x 256 time-domain reflectivity sections: folded layers, faulted
  layers, and pinch-out / thin beds. New deterministic seeds 81201–81203;
  stratified reflection events with smooth lateral amplitudes and weak
  background events. Not public benchmark data or real field observations.
- Primary condition: 35-Hz Ricker, 25-dB additive Gaussian noise (same
  acquisition model as the original experiment). Fixed stress conditions:
  25-Hz and 45-Hz Ricker at 25 dB; 35 Hz at 15 dB. All JWRNet checkpoint
  variants initialize at 40 Hz (same as the trained original). 256-sample
  non-overlapping depth windows, per-window-per-trace peak normalization;
  one shared wavelet per depth block. Three new noise seeds 91001–91003,
  fully crossed with the three training seeds, without any tuning.
- Primary endpoint is mean gain-aligned reflectivity NRMSE (each geological
  realization/region weighted equally; primary 35-Hz/25-dB only). Also
  record correlation, clean-seismic relative NRMSE, wavelet operator NRMSE,
  estimated frequency error, and section-scale SSIM. Compare all conditions
  without changing the protocol. For the primary condition, compare original
  and validation-selected extended LISTA 35 Hz (oracle frequency) and 40 Hz
  (same initialization) with identical observations, as reference controls.
- Report pairwise differences vs +0, +2000 and +5000, and the two candidate
  checkpoints. Report limitations if the independent results disagree with
  the earlier field-fitting curves; do not optimize the horizon further.
