"""Numerical retrospective review drawn from the sealed study's local tables."""
from base104 import *
from prospective import GATES,MINIMUM,OPEN
def r(k):return pd.read_csv(R/(k+".csv"),float_precision="round_trip")
def table(df):
    def fmt(x):
        if isinstance(x,float):return f"{x:.4f}" if np.isfinite(x) else "—"
        return str(x)
    return "\n".join("| "+" | ".join(map(fmt,line))+" |" for line in [df.columns,["---"]*len(df.columns),*df.itertuples(index=False,name=None)])
def main():
    sealed()
    m=r("metrics")
    roles=r("calibration")
    screen=r("screen")
    pairs=r("paired")
    fb=r("fallback").query("group=='enrolled'").set_index("key")
    swaps=r("stage_swaps")
    base=fb.loc["F0"]
    prior=fb.loc["F0_then_V102_lgb__full"]
    candidate=fb.loc["F0_then_"+policy("lgb")]
    need=int(np.ceil(candidate.Ibc*GATES["recall"][0]))
    filter1="pop=='preserve' and ((arch=='flat' and cal=='temp') or (arch in ['soft','hard','direct'] and cal=='stage'))"
    center=m.query(filter1+" and view=='blind'")
    mainrows=center[["cohort","group","family","arch","Ibc","TP","FP","recall","precision_083","AP","low","route_AP","loss","balanced","ECE"]]
    def diff(fam,group,metric):
        a=pairs[(pairs.view=="blind")&(pairs.family==fam)&(pairs.group==group)&(pairs.metric==metric)&(pairs.contrast=="hierarchy")].iloc[0]
        return f"{a.delta:+.4f} [{a.lower:+.4f}, {a.upper:+.4f}]"
    stage=r("stage_metrics").query("cohort=='later' and group=='usable' and arch=='soft' and view=='blind' and pop=='preserve' and cal in ['raw','stage']")
    losses=r("losses").query("cohort=='later' and group in ['usable','extra'] and arch=='soft' and view in ['blind','base'] and pop=='preserve' and cal=='stage'")
    f=r("feasibility").query("view=='blind'").copy()
    f["cut"]=f.cut.map(lambda x:"no calls" if x>1 else f"{x:.4f}")
    rows=[]
    for k,label in [("F0","F0 alone"),("F0_then_V102_lgb__full","V10.2 full LightGBM")]+[
           ("F0_then_"+policy(fam,arch,view=view),fam+" "+view+" "+arch) for fam in FAMILIES for view in ["blind","base","full"] for arch in ["soft","direct"]]:
        a=fb.loc[k]
        rows.append(dict(fallback=label,supported=int(a.supported),TP=int(a.TP),FP=int(a.FP),recall=a.recall,
                          precision_083=a.precision_083,FPR=a.FPR,passed=int(a.gates)))
    tests=pd.DataFrame([dict(metric=k,value=candidate[k],required=("≥ " if s>0 else "≤ ")+str(lim),
                  passed=bool(np.isfinite(candidate[k]) and (candidate[k]-lim)*s>=0)) for k,(lim,s) in GATES.items()])
    sel=r("selective").query("group=='enrolled' and view=='blind' and measure=='entropy' and arch=='soft'")
    var=r("variation").query("group=='usable' and arch=='soft'")
    ci=r("variation_paired").query("group=='usable' and arch=='soft' and metric=='AP'")
    rr=r("replay").groupby("source").agg(n=("n","sum"),passed=("passed","sum"),max_error=("max_diff","max")).reset_index()
    out=["# PHASE-ZTF V10.4 | Hierarchical classification and uncertainty",
        f"**{int(screen.passed.sum())} of {len(screen)} families passed the historical advancement screen.** Retain F0 and both pooled controls. [Research decisions](ROADMAP.md) · [Reproduction guide](README.md) · [Analysis plan](design.json)",
        f"With no redshift or host input, the soft hierarchy changed held-out historical recall by {diff('lgb','original','recall')} for LightGBM and {diff('extra','original','recall')} for Extra Trees. The later changes in AP were {diff('lgb','usable','AP')} and {diff('extra','usable','AP')}, respectively. Brackets are paired 95% percentile intervals conditional on fitted scores.",
        f"Using the blind LightGBM hierarchy when F0 abstains yields {int(candidate.TP)} of {int(candidate.Ibc)} Ibc detections and {int(candidate.FP)} false positives. The recall target on this roster requires {need} detections. The archived V10.2 full LightGBM fallback found {int(prior.TP)} with {int(prior.FP)} false positives. The older comparison assumes access to metadata whose receipt times cannot be established.",
        "## 1. Did the hierarchy improve classification?",
        "The primary historical population consists of original parents held out of every fitting role. The later sample is a previously inspected stress test. The primary flat control uses the frozen pooled V10.3 temperature calibration. Soft multiplies separately calibrated core-collapse and conditional Ibc probabilities. Direct estimates Ibc against all other classes. Hard requires at least 50% probability of core collapse and applies a conditional Ibc threshold.",
        "AP is Ibc average precision. Low is the maximum recall at FPR ≤ 2% on the probability scores. Both hard and soft retain the same three-class probabilities. Route_AP ranks hard decisions by conditional probability after the gate and puts rejected cases last. Recall uses actual locked decisions. Precision_083 is precision standardized to 8.3% prevalence. ECE is expected calibration error. Undefined precision is marked with an em dash.",
        table(mainrows.query("group=='original' or (cohort=='later' and group=='usable')")),
        "### Paired comparisons with the flat control",
        "The original group is historical. Usable and extra are later. Extra contains the usable cases outside F0 support. Changes below are after minus before, with 1,000 paired, class-stratified parent resamples. No adjustment for multiple comparisons is applied.",
        table(pairs.query("view=='blind' and group in ['original','usable','extra'] and metric in ['AP','recall'] and contrast=='hierarchy'")[["group","family","metric","delta","lower","upper"]]),
        "### Separating the architecture and calibration effects",
        "Architecture only holds the final temperature procedure fixed. Calibration only then replaces a single temperature on the hierarchy with two binary temperatures. These contrasts add to the primary AP difference. The weights comparison changes original-only training to preserved-cell expansion for the same soft hierarchy.",
        table(pairs.query("view=='blind' and group in ['original','usable'] and metric=='AP' and contrast in ['architecture_only','calibration_only','direct','weights']")[["group","family","contrast","delta","lower","upper"]]),
        "## 2. Where Ibc events were lost",
        "For missed Ibc events, miss_gate counts cases with less than 50% core-collapse probability. Among the rest, miss_conditional counts cases with less than 50% Ibc probability conditional on core collapse. Miss_cut contains the remainder. These are disjoint diagnostic categories. The soft model never discards a case at the first stage. The three missed_top columns classify the same misses by the highest probability.",
        table(losses[["group","family","view","Ibc","TP","miss_gate","miss_conditional","miss_cut","missed_top_Ia","missed_top_II","missed_top_Ibc"]]),
        "### Stage calibration on later usable parents",
        "The cc rows evaluate Ia versus core collapse. Within uses only actual core-collapse parents. Final uses Ibc versus the full usable population. Different prevalence and denominators make their AP values unsuitable for direct comparison across stages.",
        table(stage[["family","cal","stage","n","positive","AP","observed","predicted","brier","ECE","loss"]]),
        "### Exploratory stage substitutions",
        "Recombine the flat model’s implied factors and the two specialized factors after separate binary temperature fits. Each component effect averages its two marginal substitutions. The two effects sum to total. Interaction measures departure from additivity and is shown separately. These rows use a stage-calibrated flat comparator, which differs from the primary control. They are exploratory rankings and do not select a policy.",
        table(swaps.query("group in ['original','usable'] and view=='blind' and metric=='AP'")[["group","family","contrast","effect","lower","upper"]]),
        "### Historical cutoff feasibility",
        "Each model must maximize recall subject to FPR ≤ 2% and at least 70% standardized precision. The maximum precision considers only cuts within that false-positive budget. Infeasible cases make no Ibc calls. [All threshold curves](results/threshold_curves.csv.gz)",
        table(f),
        "## 3. Uncertainty and abstention",
        "These conditional perturbations hold the same later parents fixed. Mean_sd is the average within-parent standard deviation of Ibc probability. Mean_flip counts changes of any decision, averaged across parents and draws. Ibc_call_flip concerns only the Ibc versus other decision. A model making very few positive calls can be stable and still miss most Ibc events.",
        table(var[["family","source","draws","mean_sd","p90_sd","Ibc_mean_sd","mean_flip","Ibc_call_flip","true_Ibc_call_flip"]]),
        "The following ranges summarize the paired soft-minus-flat AP changes on the same later roster under each source of variation. They do not jointly cover all sources. Cutoff changes alone preserve probability ranking.",
        table(ci[["family","source","n","median","lower","upper","positive"]]),
        "### Confidence-based abstention",
        "Lower entropy limits retain more confident predictions. Risk is the classification error fraction among retained parents. Lost_Ibc includes all unsupported and rejected positives. Enrolled recall continues to count every eligible Ibc. See [the full entropy and margin grid](results/selective.csv) and [agreement checks](results/agreement.csv).",
        table(sel[["family","limit","supported","coverage","risk","supported_Ibc","lost_Ibc","TP","FP","recall","balanced"]]),
        "## 4. Input sensitivity and subgroup checks",
        "All non-blind views assume archive access to redshift where recorded. Full and mask can use historical host availability. These are input challenges. The data do not establish timely availability.",
        table(m.query(filter1+" and cohort=='later' and group=='usable' and arch in ['soft','flat'] and view!='blind'")[["family","view","arch","AP","low","TP","FP","loss","balanced"]]),
        "Other than thin, each challenge begins with the full view. Thin uses every other observing night from the blind view. Matched AP differences condition on continued support. Recall differences include support loss.",
        table(r("stress").query("group=='usable'")[["family","scenario","lost_support","Ibc_flips","mean_abs_shift","delta_AP_matched","delta_recall"]]),
        "### Calendar slices of the blind hierarchy",
        table(center.query("group in ['usable_2025','usable_2026','extra_2025','extra_2026'] and arch=='soft'")[["group","family","Ibc","TP","FP","AP","low"]]),
        "## 5. Progress towards qualification",
        "Retain F0 wherever supported and use the stated fallback elsewhere. Scores can differ in scale across branches. Coverage and call counts should accompany combined ranking metrics. The historical advancement screen is independent of these later comparisons.",
        table(pd.DataFrame(rows)),
        "### Numeric gates for F0 plus the blind LightGBM hierarchy",table(tests),
        "### Historical advancement checks",table(screen),
        f"Independent qualified Ibc contributed by this release are 0 of {MINIMUM}. The original earliest label opening is {OPEN.isoformat()}. The independent paired loss bound versus V9.7 and verified metadata availability remain outstanding.",
        "## 6. Verification",
        f"Reproduced {len(r('controls'))} archived V10.3 controls. Evaluated {roles.key.nunique()} fixed policies and {len(roles)} calibration and cutoff roles. The following counts are model–parent comparisons.",table(rr),
        "See [the operating metrics](results/metrics.csv), [subtype errors](results/subtypes.csv), [paired intervals](results/paired.csv) and [release manifest](reproduction.json). No parameter, model or threshold was selected on the later outcomes."]
    (HERE/"REVIEW.md").write_text("\n\n".join(out)+"\n",encoding="utf-8")
if __name__=="__main__":main()
