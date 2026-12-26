"""Render all counts and estimates from the saved trial files."""
from base import *
import itertools
def read(n):
    return pd.read_csv(R/(n+".csv"))
def table(t,fields=None):
    if fields:t=t[fields.split()]
    def show(x):
        if pd.isna(x):return "—"
        if isinstance(x,(float,np.floating)):return f"{x:.4f}"
        if isinstance(x,str):return x.replace("|","/").replace("lgb__","LightGBM / ").replace("extra__","Extra Trees / ").replace("__"," / ")
        return str(x)
    row=lambda vals:"| "+" | ".join(map(show,vals))+" |"
    return "\n".join([row(t.columns),row(["---"]*len(t.columns)),*(row(r) for r in t.itertuples(index=False,name=None))])
def render():
    h=read("parents")
    pop=read("population")
    scored=read("metrics")
    coeff=read("paired")
    train=read("fit")
    c=read("extension")
    new=read("broker_screen")
    mix=read("mix")
    sub=h[h.new_dated]
    flow=sub.groupby(["subtype","sample"]).size().unstack(fill_value=0)
    flow["total"]=flow.sum(axis=1)
    delta=coeff.query("contrast=='dated' and group=='extra' and metric=='AP'").set_index("learner")
    refits=read("retraining")
    rs=refits[[s for s in refits if s.startswith("delta_") and s.endswith(("_AP","_low","_loss"))]].quantile([.025,.5,.975]).T
    rs.columns=["lower","median","upper"]
    boot=rs.loc["delta_extra_AP"]
    a=read("balance_original")
    b=read("balance_dated")
    shift=read("shift")
    ext=c[c.period.eq("in_scope")].set_index("extension")[["TP","FP"]]
    gains=ext.loc["lgb__dated__gr+z"]-ext.loc["F0"]
    window=c[c.extension.isin(["F0","lgb__dated__gr+z"])]
    main=read("sensitivity")
    nuclear=read("nuclear")
    nuclear_paired=read("nuclear_paired")
    raw=read("replay")
    features=read("checkpoint_replay")
    oof=read("nuclear_roster")
    cols="key group enrolled Ibc TP FP recall precision FPR AP low loss"
    small="learner contrast group n Ibc before after delta lower upper"
    primary=scored[scored.key.isin(["F0","V10","lgb__original__gr+z","lgb__dated__gr+z","extra__original__gr+z","extra__dated__gr+z"])]
    audits=primary[primary.group.isin(["matched","extra","extra_2025","extra_2026"])]
    transfer=coeff[(coeff.metric=="AP")&coeff.contrast.isin(["transport","dated_transport","transport_after_addition","positive_only","dated_natural","undated_sensitivity"]) & (coeff.group=="extra")]
    covs=pd.concat([a,b])
    covs=covs.groupby("pool").agg(source=("n","first"),effective=("effective_n","first"),AUC=("domain_auc","first"),
                 before=("smd",lambda x:x.abs().mean()),after=("weighted_smd",lambda x:x.abs().mean())).reset_index()
    direct=coeff.query("metric=='AP' and contrast in ['redshift','nights','luminosity','posteriors','host','forced_union','rich']")
    direct=direct[((direct.group=="extra")&~direct.contrast.eq("host"))|direct.group.isin(["dense","host","posterior","all_channels","paired_thin","paired_forced"])]
    matched=main[(main.metric=="AP")&(main.group=="extra")]
    ncomplete=nuclear[nuclear.group.eq("complete")]
    relevant=read("subtypes")
    relevant=relevant[(relevant.group=="extra")&relevant.key.isin(["lgb__original__gr+z","lgb__dated__gr+z","extra__dated__gr+z"])]
    compare=primary[(primary.group=="matched")&primary.key.eq("F0")].iloc[0]
    limited=main[(main.group=="extra")&(main.control=="old_detections")&(main.variant=="cell_signed")]
    short=coeff[(coeff.metric=="AP")&(coeff.group=="extra")&(coeff.contrast=="redshift")].set_index("learner")
    priors=mix[mix.group=="extra"].set_index("pool")
    present=primary[primary.group.eq("extra") & primary.key.eq("lgb__dated__gr+z")].iloc[0]
    t=read("sensitivity_fit")
    t=t[t.key=="lgb__paired_force"].iloc[0]
    sn=sub.groupby("truth").size()
    d=h[h.original&~h.prior_support&h.truth.eq("Ibc")]
    f=h[h.dated&~h.prior_support&h.truth.eq("Ibc")]
    lines=[
      "# PHASE-ZTF V10.1 | Population and information study",
      "**Research use only. Keep F0 frozen.** The primary analysis concerns objects with usable g/r visits outside F0 support. This includes sparse light curves and some missing redshifts. The comparison is retrospective and the later population had already been examined.",
      f"The dated pool increased from {h.original.sum():,} to {h.dated.sum():,} parents. Ibc outside the original coverage increased from {len(d)} to {len(f)}. "
      f"Average precision (AP) on {int(present.enrolled)} extra cases, including {int(present.Ibc)} Ibc, changed by {delta.loc['lgb','delta']:+.3f} with LightGBM and {delta.loc['extra','delta']:+.3f} with Extra Trees. "
      f"The paired LightGBM refit interval was [{boot.lower:+.3f}, {boot.upper:+.3f}].",
      f"Using the dated LightGBM model only when F0 abstained changed total Ibc detections by {int(gains.TP):+d} and false calls by {int(gains.FP):+d}. See the year-specific results below. F0 alone reached {compare.AP:.3f} AP and {compare.low:.1%} recall at 2% FPR on its original support.",
      f"The new extra-support records were {priors.loc['Dated additions','prevalence']:.1%} Ibc. The resulting pool was {priors.loc['Expanded','prevalence']:.1%} Ibc, close to {priors.loc['Later','prevalence']:.1%} in the later audit. Matching that marginal class fraction did not ensure better ranking.",
      f"The addition of distance and rest-frame features to g/r changed AP by {short.loc['lgb','delta']:+.3f} for LightGBM and {short.loc['extra','delta']:+.3f} for Extra Trees on {short.loc['lgb','n']} extra-support parents with redshift. This comparison holds the expanded pool fixed. It does not measure the effect of expanding training.",
      "## Which data entered the study?",
      f"Screened {len(pd.read_csv(S/'bts_screen.csv')):,} catalog entries and retrieved {int(new.status.eq('ok').sum())} public alert streams. V9.7 records excluded {int(new.v97.sum())} streams. "
      f"Of {len(sub)} admitted additions, {int(sub['sample'].eq('broker').sum())} came from newly retrieved curves. The others were recovered from previously ineligible historical records. The additions include {sn.get('Ibc',0)} Ibc, {sn.get('II',0)} Type II and {sn.get('Ia',0)} Type Ia. New means new to this fit.",
      table(flow.reset_index()),
      f"Predictions for all {len(train)} primary and channel fits were saved before joining outcomes for this run. Only population models retain serialized checkpoints. The undated sensitivity pool added {int(pop.loc[pop.origin=='undated_sensitivity','n'].sum())} cases without a verified pre-cutoff classification time.",
      "Each additional case required a dated public report with a reported spectrum, matching subtype, BTS identity and a coordinate match within three arcseconds. Targeted registry retrieval may miss classifications or revisions. Labels describe the published classification. No spectrum was independently refitted.",
      table(mix),
      "## Primary comparisons",
      "Matching is by physical parent. Low denotes empirical recall at a false-positive rate (FPR) no higher than 2%. TP and FP use the actual historical decision rule. The 2025 and 2026 rows subdivide the same audit by time of peak.",
      table(audits,cols),
      "### Subtype counts outside the original coverage",
      "The primary positive class excludes IIb. Every IIb classified as Ibc is a false positive here.",
      table(relevant,"key subtype n called_Ibc called_Ia called_II abstain"),
      "### Full deployment denominators with the frozen reference",
      "Each extension forecasts only where F0 abstains. Every eligible labeled object stays in the recall denominator. The extension comparison is exploratory.",
      table(window,"extension period enrolled supported Ibc supported_Ibc TP FP recall precision FPR"),
      "### Calibration and uncertainty",
      f"{len(refits)} paired LightGBM draws recalculated model fits, historical cross-fitted scores, temperatures and cutoffs. Parent multiplicities varied within the fixed original folds, outcome, coverage and data-origin strata. Intervals include variation of the held sample. Each difference uses the original-data probe as its reference.",
      table(rs.rename_axis("difference").reset_index()),
      "Conditional intervals below use 1,000 paired resamples of held parents with the fits fixed. Tests are exploratory and unadjusted for multiple comparisons.",
      table(coeff.query("contrast=='dated' and metric=='AP'"),small),
      "## Distribution shift",
      "The domain classifier distinguishes historical visits from unlabelled 2025 visits using observation properties. AUC is its out-of-fold area under the ROC curve. Before and after are the mean absolute standardized differences across the measured properties. Effective is the effective number of weighted parents.",
      table(covs),
      table(shift[(shift.group=="extra")&(shift.truth=="Ibc")&shift.variable.isin(["night_count","peak_mag","post_span","redshift","gr_balance"])],"pool variable median_source median_later SMD KS"),
      "### Training pool and weighting contrasts",
      "The 2025 pool supplied only covariates to the transport fits. The arm with unknown label dates is a diagnostic. It cannot count as time-valid evidence.",
      table(transfer,small),
      "## Which observations contributed?",
      "Each row compares the same held objects in both arms. The redshift block includes distance, luminosity and rest-frame measurements. The luminosity-only block adds absolute peak proxies. The host row uses accepted associations. Rich adds distance, host colours and posterior medians to g/r. All channels denotes availability of those features and signed forced data. The rich estimator uses detections, with forced measurements evaluated separately.",
      table(direct,small),
      "### Coverage and signed measurements after the primary analysis",
      f"The paired-only subset contains {int(t.train)} training parents, {int(t.Ibc)} Ibc and {int(t.extra_Ibc)} Ibc outside F0 support. The cell comparisons preserve the original class weights within each coverage group. Paired fits use only training parents with both qualifying detections and forced observations. Host contrasts require accepted host colours.",
      table(matched,"learner control variant n Ibc before after delta lower upper"),
      "### Does the combined change improve recall at low false-positive rates?",
      "This comparison switches from detection-only training on the original pool to the expanded, coverage-balanced fit with signed visits. Read the low rows separately from the AP rows. Both results condition on common measurement support.",
      table(limited,"learner n Ibc metric before after delta lower upper"),
      "### External nuclear-selected sample",
      f"Out-of-fold estimates cover {int(oof.admitted.sum())} auxiliary parents. The following views share the {int(oof.complete.sum())} complete cases. These curves follow a different selection function and overlap historical parents. They are unsuitable for independent qualification.",
      table(ncomplete,"learner feature n Ibc AP partial low"),
      table(nuclear_paired.query("metric=='AP' and group!='complete'"),"learner group n Ibc delta lower upper"),
      "## Checks and limitations",
      f"Replayed {len(features)} saved study checkpoints, with the largest absolute probability error {features.max_abs.max():.3g}. "
      f"Raw input replay passed {raw.passed.sum()} of {raw.n.sum()} model–object comparisons across {raw.n.max()} unique fixtures. Verified F0 and V10 against the original metrics and checked folds, labels and protected identities.",
      "The later roster was previously opened. The availability of host associations and redshift at forecast time remains uncertain. This work cannot establish an independent performance claim, a theoretical ceiling or readiness for deployment. The previous prospective evidence requirements remain in place.",
      "See [the reproduction guide](README.md), [the exact registry evidence](reports.csv) and [the paired comparisons](results/paired.csv)."]
    (HERE/"REVIEW.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print("Rendered research review",len(scored),"metric rows",len(refits),"retraining draws",flush=True)
if __name__=="__main__":render()
