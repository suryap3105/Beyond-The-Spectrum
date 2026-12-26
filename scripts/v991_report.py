"""Render the measured qualification results and boundary-specific ROC curves."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v991_common import OUT


def md_table(frame, columns):
    lines = ["| " + " | ".join(columns.values()) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for row in frame.to_dict("records"):
        cells = []
        for key in columns:
            val = row[key]
            if pd.isna(val):
                cells.append("—")
            elif isinstance(val, (float,np.floating)):
                cells.append(f"{val:.3f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def figure():
    c = pd.read_csv(OUT/"historical/boundary_curves.csv.gz")
    fig, axes = plt.subplots(1,3,figsize=(11,3.65),sharey=True)
    for ax, boundary, title in zip(axes,["all","II","Ia"],["Ibc vs all","Ibc vs II","Ibc vs Ia"]):
        curves = c[c.boundary.eq(boundary)]
        for name, color, style in [("F0","#222222","-"),("B0.10","#9c493d","--"),
                                   ("B0.25","#327f76","-."),("B0.50","#385886",":")]:
            g = curves[curves.arm.eq(name)]
            ax.plot(100*g.FPR,100*g.recall,label=name,color=color,linestyle=style,lw=1.8)
        ax.set(xlim=(0,2),ylim=(0,100),title=title,xlabel="False-positive rate (%)")
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Ibc recall (%)")
    axes[-1].legend(loc="upper left",frameon=False)
    fig.suptitle("Chronological assessments · 1,001 physical parents")
    fig.tight_layout()
    fig.savefig(OUT/"historical/boundaries.png",dpi=170)
    plt.close(fig)


def report():
    read = lambda path: pd.read_csv(OUT/path)
    decision = json.loads((OUT/"decision.json").read_text())
    winner = decision["final_historical_choice"]
    fixed = read("historical/metrics.csv")
    interval = read("historical/paired.csv").set_index("arm")
    frozen = read("frozen/metrics.csv")
    extra = read("historical/augmentation_counts.csv")
    identity = read("acquisition/historical_identity_audit.csv.gz")
    acquired = read("acquisition/qualified.csv")
    info = read("information/metrics.csv")
    pair = read("information/paired.csv")
    secondary = read("secondary/metrics.csv")
    targets = read("later_fixed/augmentation_targets.csv")
    base_target = targets[targets.arm.eq("F0")].set_index("group")
    effects = targets[targets.group.eq(targets.arm)].copy()
    effects["control_calls"] = effects.group.map(base_target.Ibc_calls)
    effects["desired"] = effects.group.map({"D1":"fewer IIb false calls","D2":"more ordinary Ibc recovered",
        "D3":"more other Ibc recovered","D4":"fewer peculiar Ia false calls"})
    selected = read("historical/selected.csv")
    reach = read("frozen/coverage.csv")
    prospective = "A separate prospective arm qualified for registration." if decision["registration_qualified"] else "No new arm qualified for prospective registration."
    cols = dict(arm="Arm",n="Parents",Ibc="Ibc",TP="TP",FP="FP",AP="AP",pAUC02="pAUC ≤2%",low="Recall ≤2% FPR",
                precision_083="Std. precision",log_loss="Log loss",balanced_loss="Balanced loss")
    delta = interval.loc["nested selection"]
    history = fixed[fixed.population.eq("outer 4-7")]
    later_control = read("later_fixed/metrics.csv").query("population=='later Q_D' and arm=='F0'")
    comparison = pd.concat([frozen[frozen.population.eq("later Q_D")],later_control,
                            read("retrospective/metrics.csv").query("population=='later Q_D'")]).drop_duplicates("arm")
    col_info = dict(comparison="Comparison",side="Measurements",n="Parents",Ibc="Ibc",AP="AP",pAUC02="pAUC ≤2%",low="Recall ≤2% FPR")
    trained = read("historical/training_priors.csv")
    fit = trained[(trained.fold==7) & trained.route.eq("main") & trained.arm.isin(["F0","PW0","PW05","PW1"])]
    d2 = extra[(extra.fold==7) & (extra.route=="main") & (extra.arm=="D2")].groupby("subtype").parents.sum()
    new_count = int(acquired.Q_D.sum())
    combinations = OUT/"historical/conditional_combinations.csv"
    combined = ("[Conditional D5 results on the blocks where it was tested](historical/conditional_combinations.csv)"
                if combinations.exists() else "No historical prefix admitted two groups for D5.")
    figure()
    body = f"""# PHASE-ZTF V9.9.1 qualification

**Historical selection chose {winner}. {prospective} V10 promotion remains pending independent evidence.**

On the four outer assessments, the nested procedure changed Ibc AP by {delta.delta_AP:+.3f} (paired 95% interval {delta.AP_lo:+.3f} to {delta.AP_hi:+.3f}) and normalized low-FPR partial area by {delta.delta_pAUC02:+.3f} ({delta.pAUC02_lo:+.3f} to {delta.pAUC02_hi:+.3f}) against the F0 control. The final inner resamples selected {winner} in {decision['selection_frequency']:.1%} of 500 replicates. No prospective labels entered this study.

## Matched chronological results

{md_table(history,cols)}

Each fixed-arm row uses the same 1,001 assessments, including 36 Ibc. The nested procedure chooses a repair using earlier blocks for each outer forecast. Resampling repeats selection on paired parent forecasts, conditional on the fitted models, the time blocks and the combinations tested in each prefix. The frozen-objective row applies the original block objective and admission rule to this restricted candidate set. [Block metrics](historical/block_metrics.csv) · [Matched intervals](historical/paired.csv) · [Selection stability](historical/selection_stability.csv)

{md_table(selected,dict(outer="Outer block (8 = final fit)",selected="Constrained objective",frozen_objective="Frozen objective"))}

### Parent weights and boundary evidence

The global head retains the 12-row F0 prediction representation, features, DART/GOSS configuration and physical fallback. F0 samples training draws 1–11 with replacement and class-dependent replication. Each weighted arm supplies those eleven draws once per parent. Its parent totals sum to the number of fitted parents. Absolute weight scale affects regularization, so the comparison across the three fixed-row arms is the isolated test of the exponent. The effective priors below describe the weights received by LightGBM. Actual tree-level influence also depends on gradients and GOSS sampling. The table shows the final outer training prefix.

{md_table(fit,dict(arm="Arm",parents="Main parents",rows="Training rows",weight="Total training weight",Ia="Effective Ia prior",II="Effective II prior",Ibc="Effective Ibc prior"))}

The II–Ibc head uses its own training class counts to convert binary log odds to the effective prior of each global route. Each strength gets a temperature and threshold on disjoint historical roles. Conditional curves rank by pairwise conditional probability. Partial area uses linear interpolation across tied-score segments. Empirical low-FPR recall uses attainable thresholds.

![Conditional ROC on the outer assessments](historical/boundaries.png)

[Numerical curves](historical/boundary_curves.csv.gz) · [Class confusion](historical/class_confusion.csv) · [Subtype confusion](historical/subtype_confusion.csv) · [Calibration bins](historical/reliability.csv) · [Per-route training priors](historical/training_priors.csv) · [Individual parent weights by fit](weights/)

### Subtype supervision and identity

D1 adds IIb. D2 adds spectroscopic Ib, Ic and Ic-BL. D3 adds other stripped-envelope subtypes. D4 adds peculiar Ia and covariate-matched ordinary negatives. The four outer blocks contain zero spectroscopically identified IIb, so they cannot establish an IIb false-positive reduction. D5 is conditional on at least two separately admitted groups. [Admission by block](historical/admission.csv) · [Training counts by subtype](historical/augmentation_counts.csv)

{combined}

Resolving protected aliases even when the evaluation record lacked coordinates identified {int(identity[identity['sample'].eq('acquired')].protected.sum())} detection-qualified V9.9 acquisition parents with protected historical identities. The augmentation fits exclude them. The original development sample had {int(identity[identity['sample'].eq('development')].protected.sum())} such overlaps. The last outer D2 main fit added {', '.join(f'{int(n)} {s}' for s,n in d2.items())}. Small subtype samples limit interpretation.

The historical BTS search screened 361 targeted Ib, Ic and Ic-BL objects. The 36-object published Ic-BL sample yielded {new_count} unique detection-qualified additions, {', '.join(acquired.loc[acquired.Q_D,'parent'])}. Both broker snapshots and qualification outcomes are recorded. The source publication selected broad-lined events. There were no newly qualified ordinary Ib or Ic from these searches. The training cutoff retains V9.9's last-observation proxy for historical availability. [Catalogue and evidence provenance](acquisition/source.json) · [Physical-parent screen](acquisition/historical_identity_audit.csv.gz) · [Acquisition outcomes](acquisition/qualified.csv) · [Published sample](https://researchonline.ljmu.ac.uk/id/eprint/24804/)

## Already-open later cohort

{md_table(comparison,cols)}

The {winner} research fit used historical calibration and threshold roles before scoring these parents. V9.8 and SP_R8 keep their published fits. Historical matched predictions from those models keep their original cross-validation folds. [Reproduced frozen metrics](frozen/metrics.csv) · [Research-fit metrics](retrospective/metrics.csv) · [Later confusion by subtype](retrospective/subtype_confusion.csv)

The same fixed arms were also refitted with the final historical roles and frozen before this diagnostic label join. These opened-parent comparisons show the direction of the subtype effects, including IIb. They have no role in admission.

{md_table(effects,dict(group="Group",desired="Intended effect",parents="Target parents",control_calls="F0 Ibc calls",Ibc_calls="Augmented Ibc calls"))}

[All later ablations](later_fixed/metrics.csv) · [Matched later intervals](later_fixed/paired.csv) · [Later fixed-arm subtype confusion](later_fixed/subtype_confusion.csv)

{md_table(reach[reach.truth_scope.isin(['all enrolled','primary truth'])],dict(population="Population",truth_scope="Denominator",parents="Parents",abstained="V9.9 abstentions",Ibc="Ibc",Ibc_called="Ibc recovered"))}

The later cohort includes 58 parents outside the labelled primary taxonomy. They contribute to enrollment and coverage. At 32 true positives, the 2% empirical FPR constraint permits at most 22 false positives among 1,139 negatives. The saved V9.9 frontier reaches that recall with 90 false calls, a gap of 68. [Full enrollment for the research fit](retrospective/enrollment.csv)

## Which observations improve discrimination?

{md_table(info,col_info)}

{md_table(pair,dict(comparison="Added minus control",delta_AP="Δ AP",AP_lo="95% low",AP_hi="95% high",delta_pAUC02="Δ partial area",pAUC02_lo="95% low",pAUC02_hi="95% high"))}

The cadence experiment compares alternate nights with all retained detection nights on the same parents. Dense sampling requires ten visits per band, ten days before maximum and twenty after maximum. The host comparison requires an accepted SDSS association and two usable colours. The redshift comparison uses the released positive redshift for rest-frame features, luminosity and an explicit z feature. Individual redshift uncertainties were unavailable. Coverage here means the measurements available in the archive.

No outer training role had matched forced visits. The signed inference sensitivity therefore uses one detection-trained model and changes only the input measurements on 127 forced-covered test parents. No historical role had qualified transient i-band coverage under the stated cuts. The host comparison and dense-cadence comparison have nine and fifteen Ibc respectively. Their conditional intervals describe the observed blocks and the specified physical learner. They cannot establish a ceiling for all g/r classifiers. [Role-level channel support](information/support.csv) · [Parent forecasts](information/forecasts.csv.gz)

The next informative measurement is a matched dense-cadence comparison with more independently identified Ib and Ic. A historical assessment set containing IIb would also make it possible to test IIb rejection before opening prospective outcomes. Host colours merit a repeat on a larger common-support sample.

## Separate IIb-inclusive target

{md_table(secondary,dict(population="Population",arm="Inclusive-target control or refit",Ibc="Inclusive positives",TP="TP",FP="FP",AP="AP",low="Recall ≤2% FPR",pAUC02="pAUC ≤2%",balanced_loss="Balanced loss"))}

The retrospective inclusive target has 69 positives. Its frozen refit and fixed-primary comparator are scored against the same inclusive labels. These rows do not enter primary model selection. [Paired secondary intervals](secondary/paired.csv)

## Reproducibility and prospective status

The V9.9 input and forecast seals bind commit b33bf4e. The frozen verifier replays all 2,063 later checkpoint forecasts and 26 cases from raw photometry. The V9.9.1 research checkpoint has a separate raw replay. The sealed prospective V9.9 schedule permits final label opening from March 3, 2028, subject to its original enrollment and follow-up conditions. Its initial census had zero independent parents. [Decision](decision.json) · [Frozen raw replay](frozen_replay/verification/v99.json) · [Research raw replay](research_fit/raw_replay.csv) · [Protocol](../../PHASE_ZTF_V991_PROTOCOL.md)

From the repository root, verify the saved outputs or reproduce the study in an empty directory.

```powershell
runs/fourband-env/Scripts/python scripts/run_ztf_v991.py verify
runs/fourband-env/Scripts/python scripts/run_ztf_v991.py replay --output runs/v991-replay
```
"""
    (OUT/"qualification.md").write_text(body,encoding="utf-8")
