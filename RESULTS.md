# Risk control · Calibration

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/014-risk-control) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 67 · Neyman–Pearson calibration

The protected population comprised non-Ibc controls. At 0.75% target FPR and 5% violation tolerance, the minimum was 398 independent representative calibration controls. The 2020 ZTF window supplied 474. Only ascending rank 474 qualified, with a violation bound of 0.0282. ATLAS supplied only 91. A literal 20 false calls among 2,657 controls would be 0.7527%.

## Files added at this stage

* [`risk_control/calibration_results.csv`](risk_control/calibration_results.csv)
* [`risk_control/check_delivery.py`](risk_control/check_delivery.py)
* [`risk_control/comparisons.py`](risk_control/comparisons.py)
* [`risk_control/data.py`](risk_control/data.py)
* [`risk_control/diagnose.py`](risk_control/diagnose.py)
* [`risk_control/fits.py`](risk_control/fits.py)
* [`risk_control/inference.py`](risk_control/inference.py)
* [`risk_control/metrics.py`](risk_control/metrics.py)
* [`risk_control/physical.py`](risk_control/physical.py)
* [`risk_control/protocol.py`](risk_control/protocol.py)
* [`risk_control/run/protocol.json`](risk_control/run/protocol.json)
* [`risk_control/shift.py`](risk_control/shift.py)
* [`risk_control/sources.py`](risk_control/sources.py)
* [`risk_control/synthetic.py`](risk_control/synthetic.py)
* [`risk_control/temporal.py`](risk_control/temporal.py)
* [`risk_control/test_risk.py`](risk_control/test_risk.py)
* [`risk_control/umbrella.py`](risk_control/umbrella.py)
* [`risk_control/verify_sample.py`](risk_control/verify_sample.py)
