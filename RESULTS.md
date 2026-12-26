# Before the Spectrum · Subtype recovery and final results

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/001-before-the-spectrum) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

The physical ranker found **29 Ibc in 62 reviews** in the chronological confirmation. G7 was the last controlled experiment. Subsequent analyses examined failure modes, sensitivity and selection bias with the existing evidence.

| Subtype | Selected | Eligible | Completeness |
|---|---:|---:|---:|
| Ib | 3 | 29 | 10.3% |
| Ic | 16 | 47 | 34.0% |
| Ic-BL | 8 | 29 | 27.6% |
| Ib/c | 2 | 4 | 50.0% |

The selected population underrepresents Ib relative to ordinary Ic. The tiny Ib/c sample makes its fraction particularly uncertain. These exploratory counts come from [the source figure table](results/recovery.csv). See the [sensitivity analysis](manuscript_v3/release/results/sensitivity.csv), [chronological queues](host_dev/confirmation/results/queues.csv), [G7 summary](g7_round/release/outcomes/summary.csv) and [error taxonomy](posthoc_audit/tables/taxonomy.csv). Run `python verify_results.py` at the repository root for an offline check.

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 83 · Primary chronological result

P0′ returned 10, 13 and 6 Ibc across the three periods. Pooled yield was 29 in 62, precision 46.77% [34.91%, 59.02%], recall 26.61% [19.21%, 35.59%] and enrichment 8.71× [5.05×, 13.93×]. The unrounded lower bound of 5.0472 narrowly exceeded the registered 5× criterion. No period separately cleared it. P0′ admitted 108 of 109 Ibc, had physical score support for 102 admitted Ibc and left 73 below capacity.

### 84 · Seven frozen rankings

At the primary capacity, matched nested returned 25 of 62, released Superphot+ 29, SVI 15, cut-restricted SVI 20, historical combined ranking 24 and H3 26 of 59 filled. P0′ versus nested was +4 Ibc [−4, +12], p = 0.3874. No superiority claim passed. At total budgets of 25, 62 and 125, P0′ found 14, 29 and 46. Released Superphot+ found 13, 29 and 41. Nested found 10, 25 and 39. SVI found 6, 15 and 32.

### 88 · Single G7 evaluation

The protocol required a label-blind quality check with ten-percentage-point limits on fit success and admission. Three queues were locked before the single outcome join. One pooled budget of 29 applied to 956 withheld objects with 37 Ibc. C2 found 20, P0′ found 21 and the released Superphot+ fold found 14. C2 precision was 69.0% [50.8%, 82.7%], recall 54.1% [38.4%, 69.0%] and enrichment 17.82× [8.72×, 31.22×]. Both the primary 3× and secondary 5× lower-bound benchmarks passed.

### 89 · Limits of the G7 claim

C2 minus P0′ was −1 [−4, +4], within noise, with no causal explanation. C2 minus the released fold was +6 [+1, +11], descriptive only. G7 required two bands and overlapped development seasons. Earlier aggregate analyses included linked identities and informed the review of ranking, admission and pipeline shift. Registry-only matches covered 28 of 37 Ibc and zero of 919 controls. The chronological result remains primary. Neither study establishes future-season transfer.

### 90 · Exploratory post hoc audit

The disjoint cohorts contained 2,985 distinct identifiers and 146 Ibc. Rolling predictions were excluded. The trios differed by cohort. All three applicable queues missed 67 of 109 confirmation Ibc and 13 of 37 G7 Ibc. Across both cohorts, 80 of 146 were missed by all and 120 by at least one. The single-band and one-to-six-observation groups each had 18 misses among 19 Ibc. Only eight parents belonged to both.

## Files added at this stage

* [`results/recovery.csv`](results/recovery.csv)
* [`verify_results.py`](verify_results.py)
