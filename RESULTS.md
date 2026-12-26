# OANet 0.7.1 · Evidence review

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/022-observation-aware-v07-1) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 43 · 0.7.1–0.7.3 · Timing, calibration and provenance

The project traced original measurements, audited shared calibration and updated shutter-time and phase calculations for three ATLAS targets. The evidence records and technical checks remained separate from adjudication. The qualification set still had no approved parents.

## Files added at this stage

* [`observation_aware_v07_1/atlas_lineage/__init__.py`](observation_aware_v07_1/atlas_lineage/__init__.py)
* [`observation_aware_v07_1/atlas_lineage/change_notices.py`](observation_aware_v07_1/atlas_lineage/change_notices.py)
* [`observation_aware_v07_1/atlas_lineage/graph.py`](observation_aware_v07_1/atlas_lineage/graph.py)
* [`observation_aware_v07_1/atlas_lineage/validate.py`](observation_aware_v07_1/atlas_lineage/validate.py)
* [`observation_aware_v07_1/config/atlas_quality.json`](observation_aware_v07_1/config/atlas_quality.json)
* [`observation_aware_v07_1/config/dependency_rules.json`](observation_aware_v07_1/config/dependency_rules.json)
* [`observation_aware_v07_1/config/eligibility_rules.json`](observation_aware_v07_1/config/eligibility_rules.json)
* [`observation_aware_v07_1/config/experiment.json`](observation_aware_v07_1/config/experiment.json)
* [`observation_aware_v07_1/config/host_review.json`](observation_aware_v07_1/config/host_review.json)
* [`observation_aware_v07_1/config/phase_config.json`](observation_aware_v07_1/config/phase_config.json)
* [`observation_aware_v07_1/config/spectral_review.json`](observation_aware_v07_1/config/spectral_review.json)
* [`observation_aware_v07_1/dependence/__init__.py`](observation_aware_v07_1/dependence/__init__.py)
* [`observation_aware_v07_1/dependence/components.py`](observation_aware_v07_1/dependence/components.py)
* [`observation_aware_v07_1/eligibility/__init__.py`](observation_aware_v07_1/eligibility/__init__.py)
* [`observation_aware_v07_1/eligibility/authorization.py`](observation_aware_v07_1/eligibility/authorization.py)
* [`observation_aware_v07_1/eligibility/gates.py`](observation_aware_v07_1/eligibility/gates.py)
* [`observation_aware_v07_1/eligibility/review_checks.py`](observation_aware_v07_1/eligibility/review_checks.py)
* [`observation_aware_v07_1/host_adjudication/__init__.py`](observation_aware_v07_1/host_adjudication/__init__.py)
* [`observation_aware_v07_1/host_adjudication/figure.py`](observation_aware_v07_1/host_adjudication/figure.py)
* [`observation_aware_v07_1/host_adjudication/geometry.py`](observation_aware_v07_1/host_adjudication/geometry.py)
* [`observation_aware_v07_1/phase_reconstruction/__init__.py`](observation_aware_v07_1/phase_reconstruction/__init__.py)
* [`observation_aware_v07_1/phase_reconstruction/baseline.py`](observation_aware_v07_1/phase_reconstruction/baseline.py)
* [`observation_aware_v07_1/phase_reconstruction/peak_models.py`](observation_aware_v07_1/phase_reconstruction/peak_models.py)
* [`observation_aware_v07_1/phase_reconstruction/phase_posterior.py`](observation_aware_v07_1/phase_reconstruction/phase_posterior.py)
* [`observation_aware_v07_1/phase_reconstruction/time_normalization.py`](observation_aware_v07_1/phase_reconstruction/time_normalization.py)
* [`observation_aware_v07_1/recruitment/__init__.py`](observation_aware_v07_1/recruitment/__init__.py)
* [`observation_aware_v07_1/recruitment/cohort.py`](observation_aware_v07_1/recruitment/cohort.py)
* [`observation_aware_v07_1/requirements-lock.txt`](observation_aware_v07_1/requirements-lock.txt)
* [`observation_aware_v07_1/requirements-signing.txt`](observation_aware_v07_1/requirements-signing.txt)
* [`observation_aware_v07_1/run.py`](observation_aware_v07_1/run.py)
* [`observation_aware_v07_1/signatures.py`](observation_aware_v07_1/signatures.py)
* [`observation_aware_v07_1/spectral_review/__init__.py`](observation_aware_v07_1/spectral_review/__init__.py)
* [`observation_aware_v07_1/spectral_review/adjudicate.py`](observation_aware_v07_1/spectral_review/adjudicate.py)
* [`observation_aware_v07_1/spectral_review/blind.py`](observation_aware_v07_1/spectral_review/blind.py)
* [`observation_aware_v07_1/spectral_review/prepare_packets.py`](observation_aware_v07_1/spectral_review/prepare_packets.py)
* [`observation_aware_v07_1/statistical_review/__init__.py`](observation_aware_v07_1/statistical_review/__init__.py)
* [`observation_aware_v07_1/statistical_review/audit.py`](observation_aware_v07_1/statistical_review/audit.py)
* [`observation_aware_v07_1/statistical_review/derivation.py`](observation_aware_v07_1/statistical_review/derivation.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/adversarial.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/adversarial.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/coverage_report.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/coverage_report.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/event_level.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/event_level.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/exact_reference.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/exact_reference.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/interval_arithmetic.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/interval_arithmetic.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/max_block.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/max_block.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/rank_solver.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/rank_solver.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/candidate/robust_bound.py`](observation_aware_v07_1/statistical_review/frozen_spec/candidate/robust_bound.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/reference/design.py`](observation_aware_v07_1/statistical_review/frozen_spec/reference/design.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/reference/planning.py`](observation_aware_v07_1/statistical_review/frozen_spec/reference/planning.py)
* [`observation_aware_v07_1/statistical_review/frozen_spec/reference/protocol.json`](observation_aware_v07_1/statistical_review/frozen_spec/reference/protocol.json)
* [`observation_aware_v07_1/statistical_review/frozen_spec/reference/test_design.py`](observation_aware_v07_1/statistical_review/frozen_spec/reference/test_design.py)
* [`observation_aware_v07_1/statistical_review/independent_solver.py`](observation_aware_v07_1/statistical_review/independent_solver.py)
* [`observation_aware_v07_1/tests/__init__.py`](observation_aware_v07_1/tests/__init__.py)
* [`observation_aware_v07_1/tests/test_signatures.py`](observation_aware_v07_1/tests/test_signatures.py)
* [`observation_aware_v07_1/verify_baseline.py`](observation_aware_v07_1/verify_baseline.py)
