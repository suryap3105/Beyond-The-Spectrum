"""Predeclared, fixed-threshold outcomes. Never estimate a cutoff from test labels."""
from frozen import HERE,load,np,pd,insist
from scipy.stats import beta,binomtest
from clusters import adjust
from sklearn.metrics import roc_auc_score
P=load(HERE/"protocol.json")
ALPHA=1-P["confidence"]
NA=float("nan")

def bounds(k,n,alpha=ALPHA):
    if not n:return NA,NA
    insist(0<=k<=n,"Invalid binomial count")
    return (float(beta.ppf(alpha/2,k,n-k+1)) if k else 0.,
            float(beta.ppf(1-alpha/2,k+1,n-k)) if k<n else 1.)

def rate(key,k,n):
    lo,hi=bounds(k,n)
    return {key:k/n if n else NA,key+"_low":lo,key+"_high":hi}

def standardized(tpr,fpr):
    w=P["prior"]
    den=w*tpr+(1-w)*fpr
    return w*tpr/den if den>0 else NA

def estimates(tp,n,fp,m):
    insist(0<=tp<=n and 0<=fp<=m,"Impossible confusion counts")
    metrics=dict(positive=n,negative=m,TP=tp,FP=fp,FN=n-tp,TN=m-fp,
                 sample_prevalence=n/(n+m) if n+m else NA,reference_prevalence=P["prior"],
                 **rate("sensitivity",tp,n),**rate("FPR",fp,m),**rate("observed_precision",tp,tp+fp))
    tl,th=bounds(tp,n,ALPHA/2)
    fl,fh=bounds(fp,m,ALPHA/2)
    metrics.update(standardized_precision_083=standardized(metrics["sensitivity"],metrics["FPR"]),
         standardized_precision_083_low=standardized(tl,fh),standardized_precision_083_high=standardized(th,fl),
         FPR_upper95=float(beta.ppf(1-ALPHA,fp+1,m-fp)) if m and fp<m else (1. if m else NA))
    return metrics

def compare(y,d,h):
    y,d,h=[np.asarray(x,bool) for x in (y,d,h)]
    insist(y.shape==d.shape==h.shape and y.ndim==1,"Unpaired parents")
    n,m=int(y.sum()),int((~y).sum())
    rec=estimates(int(sum(y&d)),n,int(sum(~y&d)),m)
    rec.update(H_TP=int(sum(y&h)),H_FP=int(sum(~y&h)))
    for j,(kind,mask,up,down) in enumerate([("TP",y,"gained","lost"),("FP",~y,"added_FP","removed_FP")]):
        w=int(sum(mask&d&~h))
        l=int(sum(mask&h&~d))
        size=int(mask.sum())
        rec.update({up:w,down:l,"delta_"+kind:w-l,"paired_p_"+kind:
                    binomtest(w,w+l,p=.5,alternative="two-sided").pvalue if w+l else (1. if size else NA)})
        rec.update(rate(up+"_fraction",w,size))
        rec.update(rate(down+"_fraction",l,size))
        low=high=NA
        if size:
            rng=np.random.default_rng(P["bootstrap_seed"]+j)
            counts=rng.multinomial(size,np.array([w,l,size-w-l])/size,size=P["bootstrap_draws"])
            low,high=np.quantile(counts[:,0]-counts[:,1],[ALPHA/2,1-ALPHA/2])
        rec.update({"delta_"+kind+"_low":low,"delta_"+kind+"_high":high})
        if j==0:
            rec.update(delta_sensitivity=(w-l)/n if n else NA,
                       delta_sensitivity_low=low/n if n else NA,delta_sensitivity_high=high/n if n else NA)
    return rec

def budget(name):
    i,j=P["budgets"][name]
    return i/j

def evaluate(frame,calls,scope):
    # frame and calls contain the identical deduplicated, reviewed parent roster.
    insist(frame.index.equals(calls.index) and frame.index.is_unique and frame.parent.is_unique,"Duplicate or unpaired sample")
    insist(frame.truth.isin(["Ibc","Ia","II","other_CC"]).all(),"Unknowns cannot enter evaluation")
    rows=[]
    for label,mask in scope:
        group=frame.loc[mask]
        y=group.truth.eq("Ibc").values
        m=int((~y).sum())
        for method,cap in calls.columns.droplevel(2).unique():
            tag=calls.loc[mask][method,cap]
            i,j=P["budgets"][cap]
            for arm in tag.columns:
                row=compare(y,tag[arm],tag.A)
                adjust(row,y,tag[arm],tag.A,group.host_key,P)
                rows.append(dict(scope=label,analysis=method,budget=cap,model=arm,allowed=m*i//j,**row))
    return pd.DataFrame(rows)

def populations(d):
    masks=[("all",np.ones(len(d),bool))]
    # Pair one positive subtype with all controls. Other Ibc never become negatives.
    for key in [*P["positive_minima"],"ordinary"]:
        accepted=P["ordinary"] if key=="ordinary" else [key]
        masks.append((key,d.subtype.isin(accepted)|d.truth.ne("Ibc")))
    return masks

def gate(q,scores,metrics,accepted):
    # Only independently calibrated, matched five-rotation scores are eligible.
    primary=metrics[(metrics.analysis=="independent_five_rotation")&
                    (metrics.budget==P["primary_budget"])&(metrics.model==P["primary"])].set_index("scope")
    insist(primary.index.is_unique and scores.index.equals(q.index),"Ambiguous primary comparison")
    if not len(primary) or q.truth.nunique()<2 or not q.truth.eq("Ibc").any():
        return dict(status="INCOMPLETE",pass_for_external_review=False,automatic_promotion=False)
    y=q.truth.eq("Ibc").values
    limit=budget("binding")
    r=primary.loc["all"]
    def paired(z):
        return z.delta_TP_low>0 and max(z.paired_p_TP,z.block_p_TP)<P["paired_alpha"]
    auc={m:float(roc_auc_score(y,scores[m],max_fpr=limit)) for m in ["A","B"]}
    rules={
        "admissible_complete_cohort":accepted,
        "minimum_spectroscopic_Ibc":sum(y)>=P["minimum_spectroscopic_ibc"],
        "minimum_negatives":sum(~y)>=P["minimum_negatives"],
        "positive_floors":all(sum(q.subtype==k)>=v for k,v in P["positive_minima"].items()),
        "negative_coverage":set(P["negative_types"])<=set(q.subtype),
        "fixed_count_budget":r.FP<=r.allowed,
        "FPR_upper_bound":r.FPR_upper95<=limit,
        "no_H_losses":r.lost<=P["maximum_losses"],
        "meaningful_sensitivity_gain":r.delta_sensitivity>=P["required_sensitivity_gain"],
        "paired_evidence":paired(r),
        "ordinary_pooled_evidence":paired(primary.loc["ordinary"]),
        "both_ordinary_gain":all(primary.at[k,"gained"]>=P["minimum_gains_each_ordinary"] for k in P["ordinary"]),
        "no_branch_regression":all(primary.at[k,"delta_TP"]>=0 for k in P["positive_minima"]),
        "precision_lower_bound":r.standardized_precision_083_low>=P["precision_lower_floor"],
        "partial_AUC_gain":auc["B"]>auc["A"]}
    rules={k:bool(v) for k,v in rules.items()}
    prerequisites=("admissible_complete_cohort","minimum_spectroscopic_Ibc","minimum_negatives",
                   "positive_floors","negative_coverage")
    status="INCOMPLETE" if not all(rules[k] for k in prerequisites) else ("PASS_FOR_EXTERNAL_REVIEW" if all(rules.values()) else "FAIL")
    return dict(status=status,checks=rules,partial_AUC=auc,pass_for_external_review=all(rules.values()),automatic_promotion=False)
