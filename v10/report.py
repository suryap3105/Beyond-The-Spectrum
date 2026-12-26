"""Generate the review directly from scored artifacts and paired estimates."""
import json
import numpy as np
import pandas as pd
from study import F,O,ROOT,opened,areas
from prospective import GATES

def read(name):
    return pd.read_csv(O/(name+".csv"))

def table(frame,columns=None):
    if columns is not None:
        frame=frame[columns.split()]
    def fmt(v):
        if pd.isna(v):
            return "—"
        if isinstance(v,(float,np.floating)):
            return "%.4f"%v
        return str(v).replace("|","/")
    line=lambda a:"| "+" | ".join(map(fmt,a))+" |"
    return "\n".join([line(frame.columns),line(["---"]*len(frame.columns)),
                      *[line(row) for row in frame.itertuples(index=False,name=None)]])

def run():
    h,x,y,r,te=opened()
    gate=json.loads((O/"qualification.json").read_text())
    bm=json.loads((ROOT/"benchmark/audit.json").read_text())
    m=read("metrics")
    sel=read("selection")
    draws=read("bootstrap")
    chosen=sel.loc[sel.selected,"name"].item()
    win=draws.winner.eq(chosen).sum()
    c=read("contributions").query("metric=='AP'").sort_values(["subset","contribution"],ascending=[True,False])
    a=read("ablations")
    mini=read("sparse")
    sparse=mini[(mini.subset=="enrolled") & mini.arm.str.startswith("F0+")]
    cov=read("coverage")
    roles=read("roles")
    data=read("training_support")
    blocked=data.loc[~data.estimable,"comparison"].tolist()
    brief=read("paired").query("metric=='AP'")
    branch=read("branch_bootstrap")
    extended=read("nuclear_screen")
    alt=read("IIb_screen")
    yr=read("by_peak_year")
    labels=read("subtypes")
    cad=read("cadence_intervals")
    raw=read("raw_replay")
    replay=read("hybrid_replay")
    history=roles.groupby(["role","truth"]).size().unstack(fill_value=0).reset_index()
    sparse_count=roles.set_index("object_id").join(h[["Q_D"]])
    sparse_count=sparse_count[(sparse_count.role=="threshold")&~sparse_count.Q_D& (sparse_count.truth=="Ibc")]
    g=pd.DataFrame(gate["gates"])
    g["required"]=[(">=" if GATES[k][1]>0 else "<=")+str(GATES[k][0]) for k in g.index]
    fmt="arm subset enrolled supported Ibc supported_Ibc TP FP recall FPR precision precision_083 AP partial low macro_F1 loss balanced"
    fmt2="arm subset enrolled Ibc TP FP AP partial low loss"
    ci=draws[["matched_delta_F0_AP","matched_delta_F0_partial","matched_delta_F0_low",
              "matched_AP","enrolled_recall","enrolled_AP"]].quantile([.025,.5,.975]).T
    gains=branch[["added_TP","added_FP","gain_recall","gain_FPR"]].quantile([.025,.5,.975]).T
    main=m.query("arm=='V10' and subset=='matched'").iloc[0]
    base=m.query("arm=='F0' and subset=='matched'").iloc[0]
    best=c.query("subset=='usable'").iloc[0]
    num=", ".join(f"{n} {k}" for k,n in extended.query("confirmed_new").groupby("subtype").size().items()) or "none"
    noreg="Registration complete" if gate["registered"] else "Prospective registration withheld"
    status="Promoted" if gate["promoted"] else "Research use only"
    cadence=read("cadence_full")
    f0=cadence.query("arm=='F0' and subset=='matched'").set_index("view")
    roster=cov.query("group=='Ibc'").set_index("arm")
    new=read("threshold_estimates").query("population=='extra'").iloc[0]
    cal=read("thresholds")
    available=read("nuclear_screen")
    subtype=available.groupby("subtype")[["new_parent","catalog_match","confirmed_new","disagree"]].sum().reset_index()
    parts=[
    "# PHASE-ZTF V10 research review",
    f"**{status}. {noreg}.** {gate['reason']}.",
    f"The historical selection chose {chosen}. On the original matched population, AP changed from {base.AP:.3f} for F0 to {main.AP:.3f} for V10 ({main.AP-base.AP:+.4f}). "
    f"V10 scored {roster.loc['V10','scored']} of {roster.loc['V10','total']} Ibc, compared with {roster.loc['F0','scored']} for F0. At their locked thresholds the models found {roster.loc['V10','ibc_calls']} and {roster.loc['F0','ibc_calls']} respectively.",
    f"Using every night changed F0 AP from {f0.loc['alternate','AP']:.3f} to {f0.loc['all','AP']:.3f} on {f0.loc['all','enrolled']} common objects. "
    f"Recall at 2% FPR changed from {f0.loc['alternate','low']:.1%} to {f0.loc['all','low']:.1%}.",
    "## Enrollment and common support",
    table(cov),
    "Ranking and probabilistic scores use supported objects. Decision recall, false-positive rate and macro F1 retain all eligible truth rows in the stated subset. Only compare ranking on identical support. The low column is maximum attainable recall at FPR at most 2% with ties kept together. Partial is normalized ROC area through 2% FPR. Standardized precision assumes 8.3% positive prevalence.",
    table(m[m.subset.isin(["matched","enrolled"])],fmt),
    "### Calendar drift within the opened comparison",
    table(yr.query("subset=='matched'"),"year "+fmt2),
    "### Subtype confusion",
    table(labels[labels.arm.isin(["F0","V10"]) & labels.subtype.isin(["SN IIb","SN Ib","SN Ic","SN Ic-BL"])]),
    "## Selection and uncertainty",
    table(history),
    f"The threshold role had {len(sparse_count)} Ibc outside the old detection cut. A single global decision threshold is poorly supported on sparse curves.",
    table(sel.merge(draws.winner.value_counts().rename_axis("name").reset_index(name="wins"),how="left")),
    f"The selected arm won {win} of {len(draws)} retraining draws. Each stratified draw resampled within fixed parent roles, retrained V10, recalibrated, reset thresholds and reselected. The paired F0 comparator stayed frozen. Columns show 2.5%, median and 97.5% quantiles.",
    table(ci.reset_index()),
    "### Cross-fitted decision sensitivity",
    f"The exploratory per-route fit used {int(new.Ibc)} historical Ibc outside original support. In {new.no_call_fraction:.1%} of paired threshold resamples the constraints allowed no positive calls. A cutoff shown as 1.0000 can encode abstaining from positive calls via a value just above one.",
    table(read("threshold_estimates")),
    table(cal.query("subset=='enrolled'"),fmt2),
    "## Factor attribution",
    f"The largest estimated allocation of AP change over the usable population was {best.factor} ({best.contribution:+.4f}). "
    "Exact Shapley values average each switch over all orders in the four-factor design. The factorial uses missing features directly to hold the learners comparable. Deployed forecasts instead fall back to g/r when redshift is absent. Intervals resample held parents with fits held fixed. These exploratory intervals have no multiplicity correction.",
    table(c),
    table(read("redshift_intervals").query("metric=='AP'")),
    "### Matched alternate-night replay using complete checkpoints",
    "Each alternate-night view uses only the retained measurements. Posterior samples were freshly fitted when eligible. Each comparison is limited to parents supported by that model in both views.",
    table(cad.query("metric=='AP'")),
    table(read("cadence_full"),"arm subset view coverage_n covered enrolled Ibc AP partial low"),
    "### Training, channels and the alternate target",
    f"Unavailable comparisons with no added training objects include {', '.join(blocked) or 'none'}. Cadence and signed union in this table use matched observer-frame learners. The nuclear-selected cohort has separate parent-disjoint cross-validation. IIb-inclusive results use a different target.",
    table(brief),
    table(a[a.subset.isin(["historical","nuclear","measured_i","IIb_inclusive_usable"])],fmt2),
    "### Full posterior-integrated F0 refits on the date-screened training pool",
    table(read("fusion").query("subset=='matched'"),fmt2),
    "## Exploratory additional route",
    "These trials followed inspection of the primary results. All preserve the original F0 decisions where supported. The six-night training view retains up to six evenly spaced measured nights on each historical curve when usable. Later inference uses the measurements actually available. Selecting a branch after inspection is optimistic.",
    table(sparse,fmt),
    f"The six-night redshift-blind branch with specialist strength 0.50 had {len(branch)} additional refits conditional on this design and a fixed F0. These intervals exclude the post hoc search.",
    table(gains.reset_index()),
    f"Extra true positives were zero in {int((branch.added_TP==0).sum())} of {len(branch)} refits.",
    "## Provenance, validation and outstanding gates",
    table(subtype),
    f"Independent registry cross-checks on novel nuclear parents yielded {num}. The Hinds screen identified {int(alt.admissible.sum())} new admissible IIb. The forced-only head falsely flagged {int(alt.forced_call.eq('Ibc').sum())} of {int(alt.forced_call.notna().sum())} independently screened IIb negatives. These external observations do not enter the historical fit.",
    f"Verified {bm['v99_parents']} original V9.9 forecasts and {bm['F0_historical']} historical F0 forecasts. Raw replay passed {int(raw['pass'].sum())}/{len(raw)} V10 cases. Maximum hybrid replay error was {replay.error.max():.3g}.",
    table(g.rename_axis("metric").reset_index().replace({True:"Pass",False:"Fail"})),
    f"Independent support is {gate['independent_Ibc']} of {gate['independent_required']} required Ibc. The original protocol permits opening no earlier than {gate['earliest_label_join']}. Independent paired loss versus V9.7 is unavailable. Unrecorded host/redshift availability at prediction time limits applicability of historical results.",
    "See README.md for reproduction and registry sources. Detailed tables, row-level forecasts and draws are in results/."]
    (ROOT/"REVIEW.md").write_text("\n\n".join(parts)+"\n",encoding="utf-8")
    print("Rendered review",chosen,len(draws),"selection draws",len(branch),"sparse refits")
if __name__=="__main__":
    run()
