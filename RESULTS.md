# Third analysis · Sensitivity and replay

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/002-manuscript-v3) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

The exploratory comparison at 62 slots returned 29 Ibc for PR, 20 for the empirical variant, 18 at day 14 and 27 at day 30. The sampler check on 300 objects returned 15 and 16 Ibc at 50 and 200 live points. These are sensitivity estimates. The original frozen decisions remain the reference.

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 83 · Primary chronological result

P0′ returned 10, 13 and 6 Ibc across the three periods. Pooled yield was 29 in 62, precision 46.77% [34.91%, 59.02%], recall 26.61% [19.21%, 35.59%] and enrichment 8.71× [5.05×, 13.93×]. The unrounded lower bound of 5.0472 narrowly exceeded the registered 5× criterion. No period separately cleared it. P0′ admitted 108 of 109 Ibc, had physical score support for 102 admitted Ibc and left 73 below capacity.

### 88 · Single G7 evaluation

The protocol required a label-blind quality check with ten-percentage-point limits on fit success and admission. Three queues were locked before the single outcome join. One pooled budget of 29 applied to 956 withheld objects with 37 Ibc. C2 found 20, P0′ found 21 and the released Superphot+ fold found 14. C2 precision was 69.0% [50.8%, 82.7%], recall 54.1% [38.4%, 69.0%] and enrichment 17.82× [8.72×, 31.22×]. Both the primary 3× and secondary 5× lower-bound benchmarks passed.

### 90 · Exploratory post hoc audit

The disjoint cohorts contained 2,985 distinct identifiers and 146 Ibc. Rolling predictions were excluded. The trios differed by cohort. All three applicable queues missed 67 of 109 confirmation Ibc and 13 of 37 G7 Ibc. Across both cohorts, 80 of 146 were missed by all and 120 by at least one. The single-band and one-to-six-observation groups each had 18 misses among 19 Ibc. Only eight parents belonged to both.

## Files added at this stage

* [`manuscript_v3/bibliography.py`](manuscript_v3/bibliography.py)
* [`manuscript_v3/bundle.py`](manuscript_v3/bundle.py)
* [`manuscript_v3/compare.py`](manuscript_v3/compare.py)
* [`manuscript_v3/deliver.py`](manuscript_v3/deliver.py)
* [`manuscript_v3/displays.py`](manuscript_v3/displays.py)
* [`manuscript_v3/package.py`](manuscript_v3/package.py)
* [`manuscript_v3/panels.py`](manuscript_v3/panels.py)
* [`manuscript_v3/pdf_check.py`](manuscript_v3/pdf_check.py)
* [`manuscript_v3/release/code/check_release.py`](manuscript_v3/release/code/check_release.py)
* [`manuscript_v3/release/code/compare_queues.py`](manuscript_v3/release/code/compare_queues.py)
* [`manuscript_v3/release/code/export_derived.py`](manuscript_v3/release/code/export_derived.py)
* [`manuscript_v3/release/code/fit_revision.py`](manuscript_v3/release/code/fit_revision.py)
* [`manuscript_v3/release/code/ns.py`](manuscript_v3/release/code/ns.py)
* [`manuscript_v3/release/code/replay_fits.py`](manuscript_v3/release/code/replay_fits.py)
* [`manuscript_v3/release/requirements.txt`](manuscript_v3/release/requirements.txt)
* [`manuscript_v3/release/results/diagnostics.json`](manuscript_v3/release/results/diagnostics.json)
* [`manuscript_v3/release/results/sensitivity.csv`](manuscript_v3/release/results/sensitivity.csv)
* [`manuscript_v3/release/results/subset.csv`](manuscript_v3/release/results/subset.csv)
* [`manuscript_v3/revision_trace.py`](manuscript_v3/revision_trace.py)
* [`manuscript_v3/snapshot.py`](manuscript_v3/snapshot.py)
* [`manuscript_v3/trace.py`](manuscript_v3/trace.py)
