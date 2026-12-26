# Physical ranking · P0′

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/010-tail-physical) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 69 · Day 60 versus day 90

On the outer aggregate, day 60 gave 26/26 and day 90 gave 5/5. Both used the same 474 calibration negatives. A single control determined both maxima. The combined cutoff increased by 0.13147 and other scores changed too. No alternative horizon was promoted.

### 70 · 2024 shift and verification

The original 2024 extraction had 586 sparse objects and 81 insufficient fits among 1,298. Broker retrieval, eligibility and extraction changed. The data could not isolate survey cadence or targeting. Weighted conformal sensitivity moved 2024 coverage from 85.13% to 88.44% at nominal 90%. A stratified random draw took 818 of 6,277 parents across 72 strata. Only 17 had in-window spectral data and none had independent adjudication. Sampling weights could not repair nonresponse.

### 71 · Identity clearance and reference refit

The 517 previously uncertified training parents received an identifier-only check. No measured G7 match emerged. Competing names remained for two parents. They were excluded from new training but had contributed to the frozen admission pathway. Of 924 eligible 2017–2019 parents with 123 Ibc, 893 with 116 Ibc had supervised fit support. Three March 2020 controls without archived admission decisions were excluded. Calibration retained 474 controls.

### 72 · P0′, P1 and P2

P0′ refitted the existing redshift-blind recipe on the common eligible training population. It combined 94 physical descriptors with an Extra Trees rival margin, a LightGBM margin and a logistic score weighted 0.45, 0.35 and 0.20. P1 doubled positive weight. P2 used LambdaRank. In three chronological development folds their mean standardized partial areas to 1% FPR were 0.5843, 0.5655 and 0.5354.

### 73 · Power and estimation

For an assumed two extra Ibc per season at 50% overlap, planning detection probabilities were 14.9%, 9.9% and 5.4% at K of 10, 25 and 50. No budget reached 80%. The prefit rule switched the main comparison to estimation without a winner claim.

### 74 · Three seasonal capacities

Among 107 Ibc in 2,764 exposed ZTF parents, P0′ found 16, 39 and 64 in 30, 75 and 150 total reviews. P1 found 16, 39 and 61. P2 found 10, 23 and 49. P1’s standardized partial area improved by 0.0166 [0.0038, 0.0299] over P0′ without adding yield at the smaller budgets. The respective NP decisions were 3/5, 4/5 and 1/3 in TP/FP.

### 75 · Stability and calibration

Five P0′ seeds returned 16–18, 37–40 and 62–64 Ibc. Median list Jaccard overlaps were 0.690, 0.875 and 0.923. At 25 seasonal reviews the main reference found 39 of 75, or 52% precision, 39 of 107 recall and 13.43× enrichment. Removing the top calibration control alone moved the P0′ cutoff from 1.98179 to 1.60622. Diagnostic Brier loss was 0.0360 for sparse and 0.0265 for nonsparse supported objects. The subsequent comparison chose 25 seasonal reviews.

## Files added at this stage

* [`tail_physical/D_config.json`](tail_physical/D_config.json)
* [`tail_physical/E/fit.py`](tail_physical/E/fit.py)
* [`tail_physical/E/freeze.py`](tail_physical/E/freeze.py)
* [`tail_physical/E/power.py`](tail_physical/E/power.py)
* [`tail_physical/E/results.py`](tail_physical/E/results.py)
* [`tail_physical/E/verify.py`](tail_physical/E/verify.py)
* [`tail_physical/E_CONFIG.json`](tail_physical/E_CONFIG.json)
* [`tail_physical/F/check.py`](tail_physical/F/check.py)
* [`tail_physical/F/guard.py`](tail_physical/F/guard.py)
* [`tail_physical/F/identities.py`](tail_physical/F/identities.py)
* [`tail_physical/F/power.py`](tail_physical/F/power.py)
* [`tail_physical/F/trace.py`](tail_physical/F/trace.py)
* [`tail_physical/F_CONFIG.json`](tail_physical/F_CONFIG.json)
* [`tail_physical/diagnostics.py`](tail_physical/diagnostics.py)
* [`tail_physical/identity.py`](tail_physical/identity.py)
* [`tail_physical/verify.py`](tail_physical/verify.py)
