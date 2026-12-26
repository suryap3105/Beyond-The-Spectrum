# Graph and timing diagnostics

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/056-paper-diagnostics) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 26 · F–G · Graphs

The full neighbour graph recovered 3 of 83 sparse Ibc at 14 false calls against 9 at 12 for the prior classifier. At equal retrospective capacity both found nine. Better ranking of some events did not translate to a better list.

### 27 · H · Frozen timing reference

Avoiding a duplicate visit in the same filter within five days improved coverage. Enlarging the reference library did not add Ibc recoveries. The H classifier and five-day policy became the controls for later experiments. A parallel diagnostic note proposed evaluating the value of each extra measurement per unit of observing time.

## Files added at this stage

* [`paper_diagnostics/check.py`](paper_diagnostics/check.py)
* [`paper_diagnostics/class_scores.csv`](paper_diagnostics/class_scores.csv)
* [`paper_diagnostics/controls.py`](paper_diagnostics/controls.py)
* [`paper_diagnostics/dense.py`](paper_diagnostics/dense.py)
* [`paper_diagnostics/diagnose.py`](paper_diagnostics/diagnose.py)
* [`paper_diagnostics/explorer.py`](paper_diagnostics/explorer.py)
* [`paper_diagnostics/graph_study/common.py`](paper_diagnostics/graph_study/common.py)
* [`paper_diagnostics/graph_study/compare.py`](paper_diagnostics/graph_study/compare.py)
* [`paper_diagnostics/graph_study/comparison.csv`](paper_diagnostics/graph_study/comparison.csv)
* [`paper_diagnostics/graph_study/effects.py`](paper_diagnostics/graph_study/effects.py)
* [`paper_diagnostics/graph_study/features.py`](paper_diagnostics/graph_study/features.py)
* [`paper_diagnostics/graph_study/leaves.py`](paper_diagnostics/graph_study/leaves.py)
* [`paper_diagnostics/graph_study/neighbors.py`](paper_diagnostics/graph_study/neighbors.py)
* [`paper_diagnostics/graph_study/routed.py`](paper_diagnostics/graph_study/routed.py)
* [`paper_diagnostics/graph_study/sensitivity.csv`](paper_diagnostics/graph_study/sensitivity.csv)
* [`paper_diagnostics/graph_study/sensitivity.py`](paper_diagnostics/graph_study/sensitivity.py)
* [`paper_diagnostics/graph_study/swap.py`](paper_diagnostics/graph_study/swap.py)
* [`paper_diagnostics/graph_study/verify.py`](paper_diagnostics/graph_study/verify.py)
* [`paper_diagnostics/graph_study/visits.py`](paper_diagnostics/graph_study/visits.py)
* [`paper_diagnostics/matched.py`](paper_diagnostics/matched.py)
* [`paper_diagnostics/paired.py`](paper_diagnostics/paired.py)
* [`paper_diagnostics/spread.py`](paper_diagnostics/spread.py)
* [`paper_diagnostics/tree_path.py`](paper_diagnostics/tree_path.py)
