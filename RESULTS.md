# PHASE V9.9.1 · Fixed fit and nested selection

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/078-phase-v9.9.1) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 16 · V9.9.1 · Fixed fit versus selection

Four historical blocks supplied 1,001 parents and 36 Ibc. Average precision was 0.412 for F0, 0.471 for fixed B0.50 and 0.434 for nested selection. Nested gains were +0.0225 in AP [−0.0215, +0.0686] and +0.0148 in normalized partial area [−0.0561, +0.0783]. B0.50 won 61% of 500 selection resamples. Neither lower limit cleared zero. Those blocks contained no labelled IIb.

### 17 · V9.9.1 · Later common support

On the same 1,192 labelled detections with 53 Ibc, the TP and FP counts were V9.7 12/20, V9.8 16/36, posterior SP_R8 20/27, V9.9 14/14, F0 21/27 and B0.50 12/14. F0 now ranked ahead of B0.50 by AP, 0.406 versus 0.382. Including unsupported parents, V9.9 found 14 of 116 Ibc and B0.50 found 12. A separate IIb-inclusive task had 69 positives and returned 16/7.

### 18 · Cadence, new sources and the proposed prospective study

Keeping every g/r night instead of alternate nights increased AP from 0.357 to 0.479 among 398 dense parents with 15 Ibc, with uncertainty spanning zero. Searches added two eligible broad-lined Ic and no ordinary Ib or Ic. V9.9 proposed enrollment in December 2026–November 2027 and opening no earlier than 3 March 2028. The initial independent census was empty. V9.9.1 obtained no prospective promotion.

## Files added at this stage

* [`scripts/run_ztf_v991.py`](scripts/run_ztf_v991.py)
* [`scripts/v991_common.py`](scripts/v991_common.py)
* [`scripts/v991_diagnostics.py`](scripts/v991_diagnostics.py)
* [`scripts/v991_fit.py`](scripts/v991_fit.py)
* [`scripts/v991_identity.py`](scripts/v991_identity.py)
* [`scripts/v991_information.py`](scripts/v991_information.py)
* [`scripts/v991_intake.py`](scripts/v991_intake.py)
* [`scripts/v991_report.py`](scripts/v991_report.py)
* [`scripts/v991_retrospective.py`](scripts/v991_retrospective.py)
* [`scripts/v991_select.py`](scripts/v991_select.py)
* [`scripts/v991_stats.py`](scripts/v991_stats.py)
* [`scripts/v991_verify.py`](scripts/v991_verify.py)
