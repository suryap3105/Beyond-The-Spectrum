"""Numerical checks using only saved development predictions. No classifier fitting."""
from learning import *
from evaluation import readarm
from metrics import CAP
from sklearn.metrics import roc_auc_score,brier_score_loss
from g4_amendment import pool_predictions

def audit():
    t=read_features()
    members=pd.read_csv(OUT/"development_membership.csv")
    records=[]
    for key in ["prior","logit","villar","fixed_phase","dropout","two_stage"]:
        f=readarm(key)
        assert f.index.is_unique and f.oid.equals(t.oid.loc[f.index])
        assert f.y.equals(t.y.loc[f.index]) and (f.fold==t.peak_year.loc[f.index]).all()
        metricfile="baseline" if key in ("prior","logit","villar") else key
        metrics=pd.read_csv(OUT/(metricfile+"_metrics.csv"))
        metrics=metrics[(metrics.arm==key)&(metrics.comparison=="estimate")]
        for year,cur in f.groupby("fold"):
            tra,val=sets(t,year)
            assert set(cur.index)==set(val.index)
            assert set(tra.index)==set(members.loc[(members.fold==year)&members.role.eq("train"),"parent"])
            h=previous(tra,f)
            assert not len(h) or (h.fold.lt(year)&h.fold.ge(2020)).all()
            _,threshold=policy(h,False)
            np.testing.assert_allclose(cur.cut,threshold,atol=1e-12,rtol=1e-12)
            np.testing.assert_array_equal(cur.raw.ge(threshold),cur.call)
        pool,_=pool_predictions(f.reset_index())
        for group,z in [("primary",pool),("all_years",f)]+[(str(year),v) for year,v in f.groupby("fold")]:
            vals=metrics[metrics.group==group].set_index("metric").value
            for name,score in [("AP",average_precision_score(z.y,z.raw)),("pAUC",roc_auc_score(z.y,z.raw,max_fpr=CAP)),
                               ("Brier",brier_score_loss(z.y,z.raw))]:
                delta=abs(score-vals[name])
                if delta>1e-10:raise ValueError((key,group,name,delta))
                records.append(dict(arm=key,group=group,metric=name,absolute_difference=delta))
    save(pd.DataFrame(records),"development_check.csv")
    m=pd.read_csv(OUT/"calibration_predictions.csv")
    p,_=pool_predictions(m)
    losses=[]
    def loo(g,arm,metric):
        y=g.y.to_numpy()
        x=g[arm].to_numpy()
        n=len(y)
        if metric=="Brier":
            e=(x-y)**2
            return (e.sum()-e)/(n-1)
        j=np.minimum(np.floor(x*10).astype(int),9)
        bin_sums=np.bincount(j,weights=x-y,minlength=10)
        return (abs(bin_sums).sum()-abs(bin_sums[j])+abs(bin_sums[j]-(x-y)))/(n-1)
    for metric in ["Brier","ECE"]:
        diff=loo(p,"platt",metric)-loo(p,"raw",metric)
        losses.append(dict(metric=metric,N=len(p),low=diff.min(),high=diff.max(),sign_reversals=int(np.sum(diff>=0))))
    save(pd.DataFrame(losses),"calibration_deletion.csv")
    yearly=m.groupby("fold").agg(parents=("parent","size"),prior_N=("prior_N","first"),mapped=("changed_map","first"),
       calls_before=("call","sum"),calls_after=("mapped_call","sum"),ties_changed=("clipped","sum"))
    save(yearly,"calibration_policy.csv",True)
    print(len(records),max(r["absolute_difference"] for r in records),losses)
if __name__=="__main__":
    approved()
    with run("verification","development-point-estimates",PLAN):audit()
