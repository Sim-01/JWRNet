# Replay records

CPU evaluation using Python 3.12 and PyTorch 2.5.1+cpu. These files are
outputs of the release scripts, not manually entered manuscript results.

| Evaluation | Verification |
|---|---|
| Controlled benchmark | Six mode-specific models retrained and then replayed; JWRNet means agree with the reported precision. |
| Marmousi2 and ablation | All mean CSV entries identical to the archived reference. |
| SSL-BD | Archived outputs rescored and final checkpoint replayed; F1 tie-order difference documented in the audit CSV. |
| Public-data processing demo | 1536×192 input, 11 overlapping windows, amplitude restoration and common-target spectra completed. |
| Initialization sensitivity | 24 configurations; all numerical mean entries identical to the archive. |
| Synthetic wavelet mismatch | 400 rows; maximum difference from archive below 8e-16. |
| Phase and threshold diagnostics | 18 and 75 rows, respectively; maximum difference below 5e-16. |

The five cached independent reflectivity arrays passed SHA256 verification.
The three core smoke tests (operator peak, forward shapes and window
coverage) passed. New inference arrays and figures can be regenerated from
the commands in the root README; large transient outputs are omitted.
