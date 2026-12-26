"""Parent-level ranking and independently cut decisions. No learned parameters."""
from common8 import *
from scipy.stats import beta,binomtest
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc

def rank_metrics(q,v):
    y=q.truth.eq("Ibc").to_numpy()
    v=np.asarray(v)
    assert len(v)==len(q) and np.isfinite(v).all()
    out=dict(n=len(y),positive=int(y.sum()),negative=int((~y).sum()))
    for k in ("AP","AP083","AUC","pAUC","AP_II","AP_Ia"):out[k]=np.nan
    if y.any() and (~y).any():
        wt=np.where(y,.083/y.mean(),.917/(1-y.mean()))
        out.update(AP=ap(y,v),AP083=ap(y,v,sample_weight=wt),AUC=auc(y,v),pAUC=auc(y,v,max_fpr=32/1410))
        for cls in ("Ia","II"):
            incl=y|q.truth.eq(cls).to_numpy()
            if (~y&incl).any():out["AP_"+cls]=ap(y[incl],v[incl])
    return out

def interval(k,n):
    # 97.5% two-sided Clopper-Pearson per rate, at least 95% joint coverage.
    return (beta.ppf(.0125,k,n-k+1) if k else 0.,beta.ppf(.9875,k+1,n-k) if k<n else 1.)

def operating(y,d,h,draws=2000):
    y,d,h=[np.asarray(a,bool) for a in (y,d,h)]
    a,b=int(y.sum()),int((~y).sum())
    tp,fp=[int(np.sum(d&i)) for i in (y,~y)]
    g,l,add,rem=[int(np.sum(i)) for i in (y&d&~h,y&~d&h,~y&d&~h,~y&~d&h)]
    out=dict(TP=tp if a else np.nan,FP=fp if b else np.nan,gain=g,lost=l,FP_added=add,FP_removed=rem,
             deltaTP=g-l if a else np.nan,deltaFP=add-rem if b else np.nan,recall=tp/a if a else np.nan,
             FPR=fp/b if b else np.nan)
    if a and b:
        t0,t1=interval(tp,a)
        f0,f1=interval(fp,b)
        out.update(PPV083=ppv(tp/a,fp/b),PPV_low=ppv(t0,f1),PPV_high=ppv(t1,f0),
                   FPR_upper95=beta.ppf(.95,fp+1,b-fp) if fp<b else 1.)
    if a and draws:
        rng=np.random.default_rng(8041)
        for field,wins,losses,n in [("deltaTP",g,l,a),("deltaFP",add,rem,b)]:
            if not n:continue
            r=rng.multinomial(n,np.array([wins,losses,n-wins-losses])/n,size=draws)
            out[field+"_low"],out[field+"_high"]=np.quantile(r[:,0]-r[:,1],[.025,.975])
            out[field+"_p"]=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    return out

def evaluate(q,z,limits,identity):
    assert q.index.is_unique and q.parent.is_unique and z.index.equals(q.index)
    assert q.truth.isin(["Ia","II","Ibc","other_CC"]).all()
    outcomes=[];trans=[];ranking=[]
    y=q.truth.eq("Ibc").to_numpy()
    for m in "ABCD":
        rank=rank_metrics(q,z[m])
        ranking.append(dict(**identity,model=m,**rank))
        for budget in CAP:
            h=z.A.to_numpy()>limits["A"][budget]
            d=z[m].to_numpy()>limits[m][budget]
            op=operating(y,d,h)
            limit=num(sum(~y),budget)
            outcomes.append(dict(**identity,model=m,budget=budget,cut=limits[m][budget],
                allowed=limit,within_cap=op["FP"]<=limit,**rank,**op))
            flags=np.select([d&h,d,h],["both","candidate_only","H_only"],"neither")
            df=q[["parent","truth","branch"]].copy()
            df["transition"]=flags
            df["H_call"]=h
            df["model_call"]=d
            trans.append(df.reset_index().assign(**identity,model=m,budget=budget))
    return pd.DataFrame(outcomes),pd.concat(trans,ignore_index=True),pd.DataFrame(ranking)

def subtypes(q,s,limits,identity,full=True):
    out=[]
    for kind in ["all","ordinary",*BRANCHES]:
        accepted=np.ones(len(q),bool) if kind=="all" else (q.branch.isin(["Ib","Ic"]) if kind=="ordinary" else q.branch.eq(kind)).to_numpy()
        mask=q.truth.ne("Ibc").to_numpy()|accepted
        group=q.loc[mask]
        y=group.truth.eq("Ibc").to_numpy()
        for m in "ABCD":
            v=s.loc[group.index,m].to_numpy()
            d=v>limits[m]["binding"]
            h=s.loc[group.index,"A"].to_numpy()>limits["A"]["binding"]
            md=rank_metrics(group,v)
            if full:
                stats=operating(y,d,h)
            else:
                stats=dict(TP=int((d&y).sum()) if y.any() else np.nan,FP=int((d&~y).sum()) if (~y).any() else np.nan)
            out.append(dict(**identity,subtype=kind,model=m,**md,**stats))
    return out
