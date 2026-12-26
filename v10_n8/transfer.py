"""Fixed endpoint evaluation, subtype and cadence diagnostics without any fitting."""
from common8 import *
from endpoints import evaluate,subtypes,rank_metrics,operating
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

def strata(x):
    pre=x.r_rise_t.ge(2)
    post=x.r_fade_t.ge(5)
    groups={"count":np.where(x.n.lt(15),"sparse","dense"),
            "span":np.where(x.span.lt(30),"short","long"),
            "colour":np.where(x.pairs.ge(1)&x.color.notna(),"measured","missing"),
            "phase":np.select([pre&post,pre,post],["both","early_only","late_only"],"neither"),
            "snr":np.where(x.snr.ge(20),"high","low"),
            "input_bands":np.where(x.g_n.ge(1)&x.r_n.ge(1),"g_and_r","one_band_or_no_detection")}
    for k,t in groups.items():
        for a in np.unique(t):yield k,a,t==a
    yield "input_bands","multiband_with_i",np.zeros(len(x),bool)

def fit_sensitivity(qs):
    p,neg,_=populations()
    raw=pd.read_csv(B/"scores.csv.gz",usecols=["oid","seed","half_balanced"])
    rows=[]
    for seed,block in raw.groupby("seed"):
        v=block.set_index("oid").half_balanced
        t=threshold(v.loc[neg].values,"binding")
        for name in ("development","chronological"):
            q=qs[name]
            s=v.loc[q.index].values
            y=q.truth.eq("Ibc").values
            for kind,bound in [("constant_ensemble_cut",cuts()["B"]["binding"]),("draw_cut_on_same_295",t)]:
                rows.append(dict(panel=name,seed=seed,threshold_source=kind,threshold=bound,
                    TP=sum((s>bound)&y),FP=sum((s>bound)&~y),**rank_metrics(q,s)))
    return pd.DataFrame(rows)

def run():
    baseline_check()
    x=features()
    qs=panels()
    scores_all=scores()
    single=scores(True)
    rows=[];changes=[];by=[];support=[];pr=[];details=[];paired=[]
    for name,q in qs.items():
        a=x.loc[q.index].copy()
        y=q.truth.eq("Ibc")
        assert q.parent.is_unique and q.index.is_unique
        assert (a.color.notna()==a.pairs.gt(0)).all()
        a["g_share"]=a.g_n/(a.g_n+a.r_n).replace(0,np.nan)
        a["sampling_density"]=a.nights/(a.span+1)
        a["gap_days"]=a.span/(a.nights-1).where(a.nights.gt(1))
        a["increment"]=scores_all.loc[q.index,"B"]-scores_all.loc[q.index,"A"]
        info="n nights span snr g_n r_n pairs precise color err dc_rate dc_z r_dm15 r_fade_rate r_rise_t r_fade_t peak_sd g_share sampling_density gap_days increment".split()
        for group,mask in {"Ibc":y,"negative":~y,"Ia":q.truth.eq("Ia"),"II":q.truth.eq("II"),
               "ordinary":q.branch.isin(["Ib","Ic"]),**{k:q.branch.eq(k) for k in BRANCHES}}.items():
            for col in info:
                vals=a.loc[mask,col].dropna()
                support.append(dict(panel=name,group=group,feature=col,n=sum(mask),observed=len(vals),
                    available=len(vals)/sum(mask) if sum(mask) else np.nan,median=vals.median() if len(vals) else np.nan,
                    q25=vals.quantile(.25),q75=vals.quantile(.75)))
        for col in info:
            valid=a[col].notna()
            v=a.loc[valid,col]
            if y[valid].nunique()==2:
                corr=spearmanr(v,a.loc[valid,"increment"]).statistic if v.nunique()>1 else np.nan
                pr.append(dict(panel=name,feature=col,ibc=sum(y&valid),negative=sum(~y&valid),
                    higher_value_AUC=roc_auc_score(y[valid],v),correlation_with_B_increment=corr))
        meta=q[["parent","truth","branch"]].join(a[info])
        meta["panel"]=name
        for axis,group,mask in strata(a):meta.loc[mask,"stratum_"+axis]=group
        details.append(meta.reset_index())
        for agg,z in [("primary",scores_all),("single",single)]:
            if name=="development" and agg=="single":continue
            tag=dict(panel=name,aggregation=agg)
            v=z.loc[q.index]
            metrics,tr,_=evaluate(q,v,cuts(),tag)
            rows.append(metrics);changes.append(tr)
            by.extend(subtypes(q,v,cuts(),dict(**tag,axis="all",stratum="all")))
            for key,group,mask in strata(a):
                by.extend(subtypes(q.loc[mask],v.loc[mask],cuts(),dict(**tag,axis=key,stratum=group),False))
            if agg=="single":
                for m in "ABCD":
                    hi=scores_all.loc[q.index,m].values
                    lo=v[m].values
                    t=cuts()[m]["binding"]
                    r0,r1=rank_metrics(q,lo),rank_metrics(q,hi)
                    paired.append(dict(panel=name,model=m,AP_five_minus_one=r1["AP"]-r0["AP"],
                        pAUC_five_minus_one=r1["pAUC"]-r0["pAUC"],score_spearman=spearmanr(hi,lo).statistic,
                        **operating(y,hi>t,lo>t)))
    overall=pd.concat(rows)
    strat=pd.DataFrame(by)
    fit=fit_sensitivity(qs)
    for filename,table in [("operating_points.csv",overall),("paired_transitions.csv.gz",pd.concat(changes)),
                ("subtype_transfer.csv",strat.query("axis=='all'")),("stratified_transfer.csv",strat.query("axis!='all'")),
                ("measurement_support.csv",support),("feature_association.csv",pr),("rotation_effect.csv",paired),
                ("observation_ledger.csv.gz",pd.concat(details)),("fitting_sensitivity.csv",fit)]:
        csv(OUT/filename,table)
    main=overall.query("budget=='binding' and aggregation=='primary' and panel in ['development','chronological']")
    ordinary=strat.query("axis=='all' and aggregation=='primary' and subtype=='ordinary'")
    b=main[main.model.eq("B")].set_index("panel")
    assert len(ordinary)==16 and ordinary[ordinary.panel.eq("chronological")].TP.isna().all()
    assert list(b.TP)==[14,1] and list(b.FP)==[18,6]
    def wide():
        t=strat.query("axis=='all' and aggregation=='primary' and subtype!='all'")
        cols=["model","subtype"]
        parts=[t[t.panel.eq(name)].set_index(cols)[["positive","AP","TP"]].add_prefix(prefix) for name,prefix in
               [("development","Dev "),("chronological","Chron ")]]
        return pd.concat(parts,axis=1).reset_index().sort_values("model",kind="stable")
    sup=pd.DataFrame(support)
    pivot=sup.query("panel in ['development','chronological'] and group=='Ibc' and feature in ['n','span','snr','color','err','dc_rate','r_dm15','peak_sd','g_share','increment']")
    assoc=pd.DataFrame(pr)
    matches=pivot.merge(assoc,on=["panel","feature"])
    fx=fit.groupby(["panel","threshold_source"])[["TP","FP"]].agg(["min","max"])
    fx.columns=["_".join(c) for c in fx]
    p=pd.DataFrame(paired)
    enriched=ordinary.query("panel=='enriched' and model=='B'").iloc[0]
    g=main.query("panel=='development' and model=='B'").iloc[0]
    text=["# Subtype-conditioned temporal transfer","",
        "The primary comparison uses frozen binding cutoffs. The chronological panel excludes ordinary Ib and Ic. An em dash means the quantity cannot be estimated. Each subtype is compared with all non-Ibc in that same stratum. Other Ibc are excluded from that contrast.","",
        mdtable(wide()),"","## Ordinary Ib and Ic","",
        f"Development has 17 Ib and 17 Ic. The chronological sample has zero of each. The separately selected 41 ordinary additions yield {int(enriched.TP)} B calls at the unchanged cut. This is a sensitivity check only. No independent ordinary-subtype transfer estimate is available.",
        "","## Ranking, calls and uncertainty","",
        mdtable(main[["panel","model","AP083","AP_II","AP_Ia","pAUC","TP","FP","deltaTP","lost","deltaTP_low","deltaTP_high","deltaTP_p","PPV083","PPV_low","PPV_high"]]),
        "",f"B's development change at the frozen binding cut is {int(g.deltaTP):+d} TP and {int(g.deltaFP):+d} FP versus H. The retrospective 15 versus 12 comparison instead uses the labels to match 18 false alerts. On the historical chronology, ranking B at 25 false alerts recovers two Ibc. Freezing the cut gives one at six. Lower ranking quality persists at a standardized prior. Moving the boundary alone cannot restore the development ranking.",
        "","The fixed-call intervals resample class-stratified parent discordances 2,000 times. Exact two-sided paired tests compare gains and losses. Precision uses prevalence 0.083. Its conservative interval propagates two 97.5% exact binomial rate intervals jointly. All comparisons condition on the observed panel and fitted scores. Comparisons of subgroups are exploratory.",
        "","## Observation policy, support and feature relationships","",
        mdtable(matches[["panel","feature","observed","n","median","higher_value_AUC","correlation_with_B_increment"]]),
        "","The AUC here compares higher measured values in Ibc against negatives, omitting missing measurements for that feature. The correlation is with B minus H across measured events. Visits and spans increased. The class relationship for colour and colour evolution weakened descriptively. Changing subtype mix, supported fractions, cadence and selection are confounded. None of these contrasts identifies the causal effect of an observing policy. The primary histories have g/r only. Multiband rows are explicitly unestimable. The YSE branch is separate.",
        "","## Rotation aggregation","",
        mdtable(p[p.panel.eq("chronological")][["model","AP_five_minus_one","pAUC_five_minus_one","score_spearman","deltaTP","deltaFP","deltaTP_low","deltaTP_high"]]),
        "","Differences subtract the preassigned single rotation from the mean of five on identical parents. B's single-rotation sensitivity changes alert burden while retaining weak low-FPR ordering. The historical cutoff used one rotation per negative. Future recalibration must use a separate cohort with five rotations throughout.",
        "","## Fit sensitivity with parents held fixed","",
        mdtable(fx.reset_index()),"",
        "Ranges across B’s original 20 draws show fitting variability, with a constant ensemble cut and then each draw’s independently reconstructed cutoff on the same 295 negatives. They are not event-sampling intervals. No new fits of H, C or D were used to estimate fitting uncertainty.",
        "","[All strata](stratified_transfer.csv) · [Parent evidence](observation_ledger.csv.gz) · [Fixed decisions](operating_points.csv) · [Support](measurement_support.csv) · [Fitting variation](fitting_sensitivity.csv)"]
    write(OUT/"temporal_subtype_transfer.md","\n".join(text))
    print("Fixed endpoints",len(overall),"subtype and stratum contrasts",len(strat))
if __name__=="__main__":run()
