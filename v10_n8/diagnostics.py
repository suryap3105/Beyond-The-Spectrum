"""Post-analysis sensitivity checks. No change to model, thresholds or eligibility."""
from common8 import *
from sklearn.metrics import average_precision_score,roc_auc_score

def standardize(panel,q,z,reference):
    y=q.truth.eq("Ibc")
    mix=q.loc[y,"branch"].value_counts(normalize=True)
    rows=[]
    for scheme in ["prior_only","shared_subtypes","shared_mix"]:
        if scheme=="prior_only":target=mix
        elif scheme=="shared_subtypes":
            target=mix.reindex(reference.index)
            target=target/target.sum()
        else:target=reference
        w=q.branch.map((target/mix).dropna()).fillna(0).to_numpy(copy=True)
        w[~y]=0
        n=(w>0).sum()
        w*=.083/w.sum()
        ess=.083**2/(w@w)
        w[~y]=.917/sum(~y)
        for m in "ABCD":
            v=z[m].loc[q.index].values
            rows.append(dict(panel=panel,model=m,scheme=scheme,positive=n,effective_positive=ess,
               AP083=average_precision_score(y,v,sample_weight=w),
               pAUC=roc_auc_score(y,v,sample_weight=w,max_fpr=32/1410),
               fixed_recall=np.sum(w[y]*(v[y]>cuts()[m]["binding"]))/.083))
    return rows
def paired_ranks(name,q,x):
    y=q.truth.eq("Ibc").values
    vals=x.loc[q.index].values
    rng=np.random.default_rng(8871)
    pos,neg=vals[y],vals[~y]
    cap=num(len(neg),"binding")
    blocks=[]
    for i in range(20):
        a=pos[rng.integers(len(pos),size=(100,len(pos)))]
        b=neg[rng.integers(len(neg),size=(100,len(neg)))]
        cuts=np.partition(b,-cap-1,axis=1)[:,[-cap-1]]
        blocks.append((a>cuts).sum(1))
    r=np.concatenate(blocks)
    hit=(pos>np.sort(neg,axis=0)[-cap-1]).sum(0)
    for j,model in enumerate(x.columns):
        for ref in ["H","B"]:
            k=x.columns.get_loc(ref)
            low,high=np.quantile(r[:,j]-r[:,k],[.025,.975])
            yield dict(panel=name,model=model,reference=ref,rank_TP=hit[j],deltaTP=hit[j]-hit[k],low=low,high=high,draws=len(r))
def run():
    p=panels()
    chrono=p["chronological"]
    ref=chrono.loc[chrono.truth.eq("Ibc"),"branch"].value_counts(normalize=True)
    x=read(OUT/"channel_scores.csv.gz")
    z=scores()
    mix=[];intervals=[]
    for key in ["development","chronological"]:
        mix.extend(standardize(key,p[key],z,ref))
        intervals.extend(paired_ranks(key,p[key],x))
    mix=pd.DataFrame(mix)
    ci=pd.DataFrame(intervals)
    csv(OUT/"case_mix.csv",mix)
    csv(OUT/"paired_rank_sensitivity.csv",ci)
    old=pd.read_csv(OUT/"channel_contrasts.csv")
    merged=ci.query("reference=='B'").merge(old,on=["panel","model","rank_TP"],validate="one_to_one",suffixes=("_rank","_fixed"))
    assert len(merged)==len(old)
    parts=merged[merged.model.isin(["H","B","B_gate","B_plus_CC","B_plus_env","B_gate_both"])]
    write(OUT/"sensitivity.md","\n".join(["# What the transfer comparisons can establish","",
        "These additional checks were specified after the initial audit. They neither select an arm nor change a cutoff.","",
        "## Compare similar positive populations","",
        "All results standardize prevalence to 8.3%. The first comparison keeps each panel’s positive subtype frequencies. The second removes ordinary Ib/Ic in development. The third also assigns the same mix of 16 Ic-BL, three Ibn and three unspecified Ibc per 22 positives in both periods. Negative composition is unchanged within period. Effective positive count uses inverse squared normalized weights.",
        "",mdtable(mix[mix.model.isin(["A","B"])]),"",
        "Only 11 development positives remain after restricting to shared subtypes. One is Ibn. A reweighted comparison this small cannot separate selection, measurement quality, negative mix, calendar effects and physics. Historical exclusion of ordinary Ib/Ic prevents evaluating their transfer. The type-selected additions cannot repair that absence.",
        "","## Paired ranking sensitivity","",
        "Each row uses the same parents in each draw. The intervals compare the retrospective binding TP count with B, recomputing the model-specific negative cutoff within each of 2,000 paired stratified parent resamples. The two final columns are actual fixed decisions. They answer a different question.","",
        mdtable(parts[["panel","model","rank_TP","deltaTP_rank","low","high","TP","FP"]]),"",
        "Adding the frozen CC term a second time increases development ranking from 15 to 16 TP. Its chronological ranking remains two and the frozen positive count remains one. The fixed support gate reaches 15 development TP and 18 FP, retaining all three original recoveries in ranking. Its chronological operating point equals B at 1 TP and 6 FP. None provides evidence for promotion.",
        "","[Case-mix results](case_mix.csv) · [Intervals against H and B](paired_rank_sensitivity.csv)"]))
    print("Matched case mix and paired rank checks",len(mix),len(ci))
if __name__=="__main__":run()
