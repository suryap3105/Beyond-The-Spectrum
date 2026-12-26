# OANet 0.9 · Probability and workload

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/017-oanet-0.9) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 48 · 0.9 · Relative photometry

Separate ATLAS and ZTF models compared a fitted-profile forest with relative-flux morphology and observation-aware forests. The latter measured flux around the brightest sampled red detection, used local uncertainty-weighted smoothing, preserved unsupported gaps, added colour and cadence information and trained on perturbed visit subsets. ATLAS training used 625 parents with 78 Ibc. ZTF used 1,054 with 42 Ibc.

### 49 · 0.9 · Probability improvement versus discovery yield

With 74 Ibc in 650 later ATLAS parents, Brier loss fell from 0.08778 to 0.08401. At 30 reviews the yield rose from 15 to 17, paired gain +2 [−4, +9]. With 107 Ibc in 2,764 ZTF parents, Brier loss fell from 0.03475 to 0.03311. Yield rose from 11 to 12, +1 [−6, +8]. Both probability improvements had positive paired lower bounds. Neither yield gain did.

### 50 · 0.9 · Survey transfer and case review

Direct ATLAS-to-ZTF transfer had Brier loss 0.07743. Exploratory adaptation with early ZTF labels reduced it to 0.03586, compared with 0.03311 locally. Expanded evidence searches corroborated 39 Ibc, including seven of 29 annual hits. Independent adjudication remained unestablished.

### 51 · 0.9 · Explanation experiment

A separate simulated entangling circuit approximated forest scores. Its full-sample mean absolute error exceeded a classical radial kernel by 0.00083 on ATLAS and 0.00037 on ZTF. Its selected-tail R² was negative on both surveys. This measured fidelity to the forest, separately from the earlier V10 quantum classifier.

## Files added at this stage

* [`oanet_0.9/audit/paths.py`](oanet_0.9/audit/paths.py)
* [`oanet_0.9/audit/quantum.py`](oanet_0.9/audit/quantum.py)
* [`oanet_0.9/audit/replay.py`](oanet_0.9/audit/replay.py)
* [`oanet_0.9/audit/requirements.txt`](oanet_0.9/audit/requirements.txt)
* [`oanet_0.9/audit/spectral_reconciliation/ngsf_config.json`](oanet_0.9/audit/spectral_reconciliation/ngsf_config.json)
* [`oanet_0.9/audit/verify.py`](oanet_0.9/audit/verify.py)
* [`oanet_0.9/benchmark/public_data.py`](oanet_0.9/benchmark/public_data.py)
* [`oanet_0.9/check.py`](oanet_0.9/check.py)
* [`oanet_0.9/confirmation/bundle_cases.py`](oanet_0.9/confirmation/bundle_cases.py)
* [`oanet_0.9/evaluate.py`](oanet_0.9/evaluate.py)
* [`oanet_0.9/features.py`](oanet_0.9/features.py)
* [`oanet_0.9/figures.py`](oanet_0.9/figures.py)
* [`oanet_0.9/fits.py`](oanet_0.9/fits.py)
* [`oanet_0.9/labels.py`](oanet_0.9/labels.py)
* [`oanet_0.9/ledger.py`](oanet_0.9/ledger.py)
* [`oanet_0.9/models.py`](oanet_0.9/models.py)
* [`oanet_0.9/package.py`](oanet_0.9/package.py)
* [`oanet_0.9/repair/adjudication/browser_check.py`](oanet_0.9/repair/adjudication/browser_check.py)
* [`oanet_0.9/repair/adjudication/engines.py`](oanet_0.9/repair/adjudication/engines.py)
* [`oanet_0.9/repair/adjudication/reader.js`](oanet_0.9/repair/adjudication/reader.js)
* [`oanet_0.9/repair/adjudication/verify.py`](oanet_0.9/repair/adjudication/verify.py)
* [`oanet_0.9/repair/assessment/followup.py`](oanet_0.9/repair/assessment/followup.py)
* [`oanet_0.9/repair/assessment/import_reviews.py`](oanet_0.9/repair/assessment/import_reviews.py)
* [`oanet_0.9/repair/assessment/package.py`](oanet_0.9/repair/assessment/package.py)
* [`oanet_0.9/repair/baseline.py`](oanet_0.9/repair/baseline.py)
* [`oanet_0.9/repair/checks.py`](oanet_0.9/repair/checks.py)
* [`oanet_0.9/repair/classify.py`](oanet_0.9/repair/classify.py)
* [`oanet_0.9/repair/common.py`](oanet_0.9/repair/common.py)
* [`oanet_0.9/repair/diagnostics.py`](oanet_0.9/repair/diagnostics.py)
* [`oanet_0.9/repair/freeze.py`](oanet_0.9/repair/freeze.py)
* [`oanet_0.9/repair/ngsf.py`](oanet_0.9/repair/ngsf.py)
* [`oanet_0.9/repair/package.py`](oanet_0.9/repair/package.py)
* [`oanet_0.9/repair/quantum.py`](oanet_0.9/repair/quantum.py)
* [`oanet_0.9/repair/refit.py`](oanet_0.9/repair/refit.py)
* [`oanet_0.9/repair/replay.py`](oanet_0.9/repair/replay.py)
* [`oanet_0.9/repair/spectral-requirements.txt`](oanet_0.9/repair/spectral-requirements.txt)
* [`oanet_0.9/repair/statistics.py`](oanet_0.9/repair/statistics.py)
* [`oanet_0.9/repair/teachers.py`](oanet_0.9/repair/teachers.py)
* [`oanet_0.9/reproduce.py`](oanet_0.9/reproduce.py)
* [`oanet_0.9/requirements.txt`](oanet_0.9/requirements.txt)
* [`oanet_0.9/results/metrics.csv`](oanet_0.9/results/metrics.csv)
* [`oanet_0.9/sensitivity.py`](oanet_0.9/sensitivity.py)
* [`oanet_0.9/spectral/diagnostics.py`](oanet_0.9/spectral/diagnostics.py)
* [`oanet_0.9/spectral/observing.py`](oanet_0.9/spectral/observing.py)
* [`oanet_0.9/spectral/package_revision.py`](oanet_0.9/spectral/package_revision.py)
* [`oanet_0.9/spectral/paired.py`](oanet_0.9/spectral/paired.py)
* [`oanet_0.9/spectral/readers.py`](oanet_0.9/spectral/readers.py)
* [`oanet_0.9/spectral/sage-requirements.txt`](oanet_0.9/spectral/sage-requirements.txt)
* [`oanet_0.9/tests/test_audit.py`](oanet_0.9/tests/test_audit.py)
* [`oanet_0.9/tests/test_methods.py`](oanet_0.9/tests/test_methods.py)
* [`oanet_0.9/transfer.py`](oanet_0.9/transfer.py)
* [`oanet_0.9/typeset.py`](oanet_0.9/typeset.py)
* [`oanet_0.9/villar.py`](oanet_0.9/villar.py)
