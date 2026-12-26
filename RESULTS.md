# Exploratory error audit

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/005-posthoc-audit) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 90 · Exploratory post hoc audit

The disjoint cohorts contained 2,985 distinct identifiers and 146 Ibc. Rolling predictions were excluded. The trios differed by cohort. All three applicable queues missed 67 of 109 confirmation Ibc and 13 of 37 G7 Ibc. Across both cohorts, 80 of 146 were missed by all and 120 by at least one. The single-band and one-to-six-observation groups each had 18 misses among 19 Ibc. Only eight parents belonged to both.

### 91 · Disagreement and spectral review

The confirmation P0′ and released lists shared 30 of 62 slots. Each found nine Ibc in its 32 exclusive places. C2 and P0′ shared 22 of 29 G7 places. Sixteen distinct selected IIb across both evaluations were reviewed descriptively. Eighty-five distinct priority objects were flagged for qualified spectral review. No label was changed. In G7, C2 recovered 16 of 28 registry-only and four of nine other Ibc. The confirmation had 43 Ibc with unknown exposure.

## Files added at this stage

* [`posthoc_audit/atlas.py`](posthoc_audit/atlas.py)
* [`posthoc_audit/audit.py`](posthoc_audit/audit.py)
* [`posthoc_audit/plot.py`](posthoc_audit/plot.py)
* [`posthoc_audit/tables/fit_distributions.csv`](posthoc_audit/tables/fit_distributions.csv)
* [`posthoc_audit/tables/pairwise_inventory.csv`](posthoc_audit/tables/pairwise_inventory.csv)
* [`posthoc_audit/tables/taxonomy.csv`](posthoc_audit/tables/taxonomy.csv)
* [`posthoc_audit/verify_atlas.js`](posthoc_audit/verify_atlas.js)
* [`posthoc_audit/verify_tables.py`](posthoc_audit/verify_tables.py)
