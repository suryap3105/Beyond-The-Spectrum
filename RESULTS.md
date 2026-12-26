# V10.N6 · Corrected verification

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/039-v10-n6-review) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 35 · N6 · Interpolation correction

An observation in the wrong filter could hide a long same-band gap. The corrected check used consecutive qualifying measurements in the same filter. The two-screen union exceeded both matched false-positive budgets. A half-strength residual correction instead found 15 Ibc at 18 false positives against H’s 12. Its paired gain interval was −2 to +9.

## Files added at this stage

* [`v10_n6_review/features.py`](v10_n6_review/features.py)
* [`v10_n6_review/finish.py`](v10_n6_review/finish.py)
* [`v10_n6_review/refit.py`](v10_n6_review/refit.py)
* [`v10_n6_review/repair.py`](v10_n6_review/repair.py)
* [`v10_n6_review/test_correction.py`](v10_n6_review/test_correction.py)
* [`v10_n6_review/tests/estimator_parity.py`](v10_n6_review/tests/estimator_parity.py)
