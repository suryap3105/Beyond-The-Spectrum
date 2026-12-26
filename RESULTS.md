# Ibc comparison · Physical hypotheses

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/016-ibc-comparison) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 52 · Benchmark reconstruction

The comparison separated published-fold inputs, chronological blocks, full light curves, survey-native trigger windows and an unusually narrow Ia-versus-Ibc intersection. The local empirical ensemble combined multiclass boosting, pairwise probabilities and Extra Trees. Earlier original Superphot+ outputs used a different five-class problem.

### 53 · Four physical hypotheses

The new fits compared SALT2 Type Ia surfaces, Arnett-type radioactive diffusion, a Popov-like Type II plateau and diffusion with an early shock-cooling component. The fitting objective combined residuals, measurement errors, a 4% peak-flux floor and parameter penalties. The pipeline recorded competing losses, residuals, fitted parameters, bound hits and their differences. A free-redshift fit estimated redshift internally without a supplied catalogue value.

### 54 · Fold and chronological benchmarks

Average precision without redshift on 4,372 parents with 177 Ibc was 0.424 for archived Superphot+, 0.508 empirical, 0.550 physical and 0.583 fusion. With redshift on 4,358 parents with 176 Ibc it was 0.465, 0.562, 0.608 and 0.622. On four chronological blocks with 36 Ibc among 1,001 parents, empirical, physical and fusion AP were 0.456, 0.505 and 0.522. Different class definitions and support limit comparisons.

### 55 · Why the highest AP was misleading

The Ia-versus-Ibc intersection of three archives had 1,016 parents and 83 Ibc. A dual fit achieved AP 0.935 without supplied redshift and 0.959 with spectroscopy. The restriction excluded difficult competitors and used different observation windows. These scores cannot describe a general survey stream.

### 56 · Physical validation

Synthetic recovery used 64 events per family at each of two cadences, sharing the fitting equations with the generator. A real stress panel of 96 training objects tested start dependence, priors and noise. The original fixed-redshift instability counts were SALT2 0, diffusion 47, plateau 22 and cooling 54. A refined search reduced them to 0, 0, 3 and 4. Frozen classifiers kept the original optimizer. Plateau nickel-mass error was 0.306 dex even when duration error was 0.025 dex.

### 57 · Paired redshift test

The original routed comparisons changed several factors. A structurally matched ZTF comparison on 2,764 parents gave AP 0.5016 free versus 0.5008 assisted, a difference of −0.0008 [−0.0476, +0.0519]. Among 2,171 with shared redshift support, AP changed from 0.5354 to 0.5338. Timely availability was documented for zero of 2,764 in the later audit, so assisted results remained exploratory.

### 58 · The original 65 identities

A retrospective cutoff at the 65th highest-scoring true Ibc produced a list of 128 objects with 65 true and 63 false calls. Preserving those same 65 became a separate goal. The earlier cost rule gave 55/50, a subsequent automatic comparison 67/49, and confirmation checks 68/47. The last retained 60 of the original 65. A post hoc 36-FP cutoff in the precision study yielded only 52 TP.

### 59 · Early and late evidence

Limits, colours, competing class scores and host comparisons were combined. The list-dependent panel returned 68/46 preserving all 65. The corresponding automatic panel returned 68/37 but kept only 60. Equal totals could conceal loss of original positives.

### 60 · Extended rejection rules

Additional phase views, late plateau and red-shoulder evidence, distance checks, corroboration and stability filters moved the list-dependent panel from 68/46 to 70/29, 70/25, 70/21 and finally 70/20. All 65 original identities survived. Sparse recovery stayed at 16 of 31 while sparse false calls fell from 13 to four. Both new recoveries over 68/46 were denser cases.

### 61 · Fully automatic classifier

The new route admitted from measurements, specialist scores and diagnostics without a supplied list. An earlier version returned 66/25 and retained 60 of 65. The full version returned 71/20 and retained all 65. Six false positives were IIb. Removing supplemental redshifts gave 65/23 with 60 retained. Removing 35% of visits gave 50/29 and retained 46. Historical error analysis and extra inputs prevent a fair comparison with later blind models.

### 62 · Protected union and transfer

Protection against veto losses yielded 74/39. A wider variant gave 75/40. A diagnostic combination kept 74 at 30 false calls but lost two of the protected recoveries on the earlier 2024 snapshot. That 1,298-parent snapshot contained 52 Ibc. The full automatic, blind and protected assisted models returned 23/26, 18/23 and 26/32. It overlaps the subsequent cleared evaluation. No independent 74/20 result was established.

### 63 · Broadband hydrogen

The Hα/Hβ suppression contrast reached ROC AUC 0.547. On 34 IIb and 107 Ibc the specialist AUC changed from 0.8103 to 0.8106. The later IIb specialist achieved 0.825 overall but 0.556 inside the automatic candidate list. For peculiar Ia, AUC fell from 0.905 overall to 0.704 on that list with only two contaminants.

### 64 · Direct spectra

Rest-frame Balmer troughs, pseudo-equivalent widths and template margins were tested. On 12 IIb versus 17 Ibc, joint-trough AUC was 0.686 [0.461, 0.892] and template-margin AUC 0.907 [0.770, 1.000]. A separate selected library challenge separated 10 IIb from 32 Ibc perfectly at the first epoch. In the actual protected list spectra covered 12 of 74 positives and zero of 39 controls. A veto removed one true and zero false calls. No label was changed.

## Files added at this stage

* [`ibc_comparison/auto_broker.py`](ibc_comparison/auto_broker.py)
* [`ibc_comparison/auto_data.py`](ibc_comparison/auto_data.py)
* [`ibc_comparison/auto_dev.py`](ibc_comparison/auto_dev.py)
* [`ibc_comparison/auto_eval.py`](ibc_comparison/auto_eval.py)
* [`ibc_comparison/auto_fallback.py`](ibc_comparison/auto_fallback.py)
* [`ibc_comparison/auto_fit.py`](ibc_comparison/auto_fit.py)
* [`ibc_comparison/auto_forecast.py`](ibc_comparison/auto_forecast.py)
* [`ibc_comparison/auto_infer.py`](ibc_comparison/auto_infer.py)
* [`ibc_comparison/auto_observe.py`](ibc_comparison/auto_observe.py)
* [`ibc_comparison/auto_policy.py`](ibc_comparison/auto_policy.py)
* [`ibc_comparison/auto_rolling.py`](ibc_comparison/auto_rolling.py)
* [`ibc_comparison/auto_shift.py`](ibc_comparison/auto_shift.py)
* [`ibc_comparison/auto_validate.py`](ibc_comparison/auto_validate.py)
* [`ibc_comparison/binary_checks.py`](ibc_comparison/binary_checks.py)
* [`ibc_comparison/boundary.py`](ibc_comparison/boundary.py)
* [`ibc_comparison/boundary_cost.py`](ibc_comparison/boundary_cost.py)
* [`ibc_comparison/candidate.py`](ibc_comparison/candidate.py)
* [`ibc_comparison/classifier.py`](ibc_comparison/classifier.py)
* [`ibc_comparison/common.py`](ibc_comparison/common.py)
* [`ibc_comparison/controls.py`](ibc_comparison/controls.py)
* [`ibc_comparison/direct/additional.py`](ibc_comparison/direct/additional.py)
* [`ibc_comparison/direct/archive_fit.py`](ibc_comparison/direct/archive_fit.py)
* [`ibc_comparison/direct/audit.py`](ibc_comparison/direct/audit.py)
* [`ibc_comparison/direct/blind.py`](ibc_comparison/direct/blind.py)
* [`ibc_comparison/direct/challenge.py`](ibc_comparison/direct/challenge.py)
* [`ibc_comparison/direct/extra.py`](ibc_comparison/direct/extra.py)
* [`ibc_comparison/direct/guard.py`](ibc_comparison/direct/guard.py)
* [`ibc_comparison/direct/history.py`](ibc_comparison/direct/history.py)
* [`ibc_comparison/direct/hydrogen.py`](ibc_comparison/direct/hydrogen.py)
* [`ibc_comparison/direct/joint.py`](ibc_comparison/direct/joint.py)
* [`ibc_comparison/direct/metrics.csv`](ibc_comparison/direct/metrics.csv)
* [`ibc_comparison/direct/rare.py`](ibc_comparison/direct/rare.py)
* [`ibc_comparison/direct/retention.py`](ibc_comparison/direct/retention.py)
* [`ibc_comparison/direct/review.py`](ibc_comparison/direct/review.py)
* [`ibc_comparison/direct/specificity.py`](ibc_comparison/direct/specificity.py)
* [`ibc_comparison/direct/spectral_audit.py`](ibc_comparison/direct/spectral_audit.py)
* [`ibc_comparison/direct/subtypes.py`](ibc_comparison/direct/subtypes.py)
* [`ibc_comparison/direct/transfer.py`](ibc_comparison/direct/transfer.py)
* [`ibc_comparison/early/ablation.csv`](ibc_comparison/early/ablation.csv)
* [`ibc_comparison/early/paired.csv`](ibc_comparison/early/paired.csv)
* [`ibc_comparison/early_ablate.py`](ibc_comparison/early_ablate.py)
* [`ibc_comparison/early_audit.py`](ibc_comparison/early_audit.py)
* [`ibc_comparison/early_context.py`](ibc_comparison/early_context.py)
* [`ibc_comparison/early_decisions.py`](ibc_comparison/early_decisions.py)
* [`ibc_comparison/early_fetch.py`](ibc_comparison/early_fetch.py)
* [`ibc_comparison/early_guard.py`](ibc_comparison/early_guard.py)
* [`ibc_comparison/early_physics.py`](ibc_comparison/early_physics.py)
* [`ibc_comparison/early_policy.py`](ibc_comparison/early_policy.py)
* [`ibc_comparison/early_predict.py`](ibc_comparison/early_predict.py)
* [`ibc_comparison/early_reject.py`](ibc_comparison/early_reject.py)
* [`ibc_comparison/early_sources.py`](ibc_comparison/early_sources.py)
* [`ibc_comparison/early_specialist.py`](ibc_comparison/early_specialist.py)
* [`ibc_comparison/early_train.py`](ibc_comparison/early_train.py)
* [`ibc_comparison/early_verify.py`](ibc_comparison/early_verify.py)
* [`ibc_comparison/early_wise.py`](ibc_comparison/early_wise.py)
* [`ibc_comparison/extend_ablate.py`](ibc_comparison/extend_ablate.py)
* [`ibc_comparison/extend_agreement.py`](ibc_comparison/extend_agreement.py)
* [`ibc_comparison/extend_audit.py`](ibc_comparison/extend_audit.py)
* [`ibc_comparison/extend_automatic.py`](ibc_comparison/extend_automatic.py)
* [`ibc_comparison/extend_check.py`](ibc_comparison/extend_check.py)
* [`ibc_comparison/extend_comparison.py`](ibc_comparison/extend_comparison.py)
* [`ibc_comparison/extend_confirm.py`](ibc_comparison/extend_confirm.py)
* [`ibc_comparison/extend_context.py`](ibc_comparison/extend_context.py)
* [`ibc_comparison/extend_corroborate.py`](ibc_comparison/extend_corroborate.py)
* [`ibc_comparison/extend_decisions.py`](ibc_comparison/extend_decisions.py)
* [`ibc_comparison/extend_distance.py`](ibc_comparison/extend_distance.py)
* [`ibc_comparison/extend_features.py`](ibc_comparison/extend_features.py)
* [`ibc_comparison/extend_final.py`](ibc_comparison/extend_final.py)
* [`ibc_comparison/extend_ia.py`](ibc_comparison/extend_ia.py)
* [`ibc_comparison/extend_model.py`](ibc_comparison/extend_model.py)
* [`ibc_comparison/extend_photometry.py`](ibc_comparison/extend_photometry.py)
* [`ibc_comparison/extend_plain.py`](ibc_comparison/extend_plain.py)
* [`ibc_comparison/extend_policy.py`](ibc_comparison/extend_policy.py)
* [`ibc_comparison/extend_repeat.py`](ibc_comparison/extend_repeat.py)
* [`ibc_comparison/extend_replay.py`](ibc_comparison/extend_replay.py)
* [`ibc_comparison/extend_sample.py`](ibc_comparison/extend_sample.py)
* [`ibc_comparison/extend_spectra.py`](ibc_comparison/extend_spectra.py)
* [`ibc_comparison/extend_stability.py`](ibc_comparison/extend_stability.py)
* [`ibc_comparison/extend_verify.py`](ibc_comparison/extend_verify.py)
* [`ibc_comparison/extended/ablation.csv`](ibc_comparison/extended/ablation.csv)
* [`ibc_comparison/extended/paired.csv`](ibc_comparison/extended/paired.csv)
* [`ibc_comparison/extra_training.py`](ibc_comparison/extra_training.py)
* [`ibc_comparison/fit_bank.py`](ibc_comparison/fit_bank.py)
* [`ibc_comparison/fit_validation.py`](ibc_comparison/fit_validation.py)
* [`ibc_comparison/followup.py`](ibc_comparison/followup.py)
* [`ibc_comparison/history.py`](ibc_comparison/history.py)
* [`ibc_comparison/learn.py`](ibc_comparison/learn.py)
* [`ibc_comparison/numerics.py`](ibc_comparison/numerics.py)
* [`ibc_comparison/paired.csv`](ibc_comparison/paired.csv)
* [`ibc_comparison/phase.py`](ibc_comparison/phase.py)
* [`ibc_comparison/physics.py`](ibc_comparison/physics.py)
* [`ibc_comparison/pivot_archive.py`](ibc_comparison/pivot_archive.py)
* [`ibc_comparison/pivot_decisions.py`](ibc_comparison/pivot_decisions.py)
* [`ibc_comparison/pivot_folds.py`](ibc_comparison/pivot_folds.py)
* [`ibc_comparison/pivot_model.py`](ibc_comparison/pivot_model.py)
* [`ibc_comparison/pivot_results.py`](ibc_comparison/pivot_results.py)
* [`ibc_comparison/pivot_uncertainty.py`](ibc_comparison/pivot_uncertainty.py)
* [`ibc_comparison/pivot_verify.py`](ibc_comparison/pivot_verify.py)
* [`ibc_comparison/precision/paired.csv`](ibc_comparison/precision/paired.csv)
* [`ibc_comparison/precision_audit.py`](ibc_comparison/precision_audit.py)
* [`ibc_comparison/precision_check.py`](ibc_comparison/precision_check.py)
* [`ibc_comparison/precision_confirm.py`](ibc_comparison/precision_confirm.py)
* [`ibc_comparison/precision_cooling.py`](ibc_comparison/precision_cooling.py)
* [`ibc_comparison/precision_data.py`](ibc_comparison/precision_data.py)
* [`ibc_comparison/precision_final.py`](ibc_comparison/precision_final.py)
* [`ibc_comparison/precision_fusion.py`](ibc_comparison/precision_fusion.py)
* [`ibc_comparison/precision_inference.py`](ibc_comparison/precision_inference.py)
* [`ibc_comparison/precision_metrics.py`](ibc_comparison/precision_metrics.py)
* [`ibc_comparison/precision_model.py`](ibc_comparison/precision_model.py)
* [`ibc_comparison/precision_onset.py`](ibc_comparison/precision_onset.py)
* [`ibc_comparison/precision_pair.py`](ibc_comparison/precision_pair.py)
* [`ibc_comparison/precision_policy.py`](ibc_comparison/precision_policy.py)
* [`ibc_comparison/precision_refine.py`](ibc_comparison/precision_refine.py)
* [`ibc_comparison/precision_robust.py`](ibc_comparison/precision_robust.py)
* [`ibc_comparison/precision_screen.py`](ibc_comparison/precision_screen.py)
* [`ibc_comparison/precision_stress.py`](ibc_comparison/precision_stress.py)
* [`ibc_comparison/precision_templates.py`](ibc_comparison/precision_templates.py)
* [`ibc_comparison/precision_trade.py`](ibc_comparison/precision_trade.py)
* [`ibc_comparison/precision_verify.py`](ibc_comparison/precision_verify.py)
* [`ibc_comparison/public.py`](ibc_comparison/public.py)
* [`ibc_comparison/replay_pivot.py`](ibc_comparison/replay_pivot.py)
* [`ibc_comparison/robust.py`](ibc_comparison/robust.py)
* [`ibc_comparison/routed.py`](ibc_comparison/routed.py)
* [`ibc_comparison/run_pivot.py`](ibc_comparison/run_pivot.py)
* [`ibc_comparison/save_models.py`](ibc_comparison/save_models.py)
* [`ibc_comparison/sensitivity.csv`](ibc_comparison/sensitivity.csv)
* [`ibc_comparison/specialists.py`](ibc_comparison/specialists.py)
* [`ibc_comparison/surfaces.py`](ibc_comparison/surfaces.py)
* [`ibc_comparison/survey.py`](ibc_comparison/survey.py)
* [`ibc_comparison/uncertainty.py`](ibc_comparison/uncertainty.py)
* [`ibc_comparison/verify.py`](ibc_comparison/verify.py)
* [`ibc_comparison/verify_policy.py`](ibc_comparison/verify_policy.py)
