"""Exploratory post-lock stage substitutions and threshold feasibility. No threshold changes."""
from score104 import read_scores
from policy104 import *
from score102 import ranks
def feasibility(t,p,arch):
    score=ranking(p,arch)
    ix=np.argsort(-score,kind="stable")
    ends=np.r_[np.diff(score[ix])!=0,True]
    pos=t[ix]==2
    tp=np.cumsum(pos)[ends];fp=np.cumsum(~pos)[ends]
    rec=tp/pos.sum()
    rate=fp/(~pos).sum()
    pp=.083*rec/(.083*rec+.917*rate)
    keep=score[ix][ends]>=0
    return pd.DataFrame(dict(threshold=score[ix][ends][keep],TP=tp[keep],FP=fp[keep],recall=rec[keep],
              FPR=rate[keep],precision_083=pp[keep],feasible=((pp>=.70)&(rate<=.02)&(tp>0))[keep]))
def main():
    h,y,tr,te,tests,pred=read_scores()
    configs=json.loads((R/"models.json").read_text())
    f=pd.read_csv(V.R/"routes.csv",index_col=0).loc[h.index[tr],"fold"].to_numpy()
    out=[];front=[];mix=[]
    for fam in FAMILIES:
        for view in ["blind","base","full"]:
            raw=inputs((fam,"preserve",view),h,tr,te)
            _,t=roles(f,-1)
            if view!="blind":t&=h.redshift.gt(0).values[tr]
            for arch,cal in [("flat","temp"),("direct","stage"),("soft","stage"),("hard","stage")]:
                name=policy(fam,arch,cal,view=view)
                cfg=configs[name]
                p=forecast(raw["oof"][t],arch,cal,cfg["params"])
                curve=feasibility(y[tr][t],p,arch)
                front.append(curve.assign(key=name))
                ok=curve[curve.feasible]
                low=curve[curve.FPR<=.02]
                assert (cfg["cut"]>1)==ok.empty
                got=decision(p,arch,cfg["cut"])==2
                out.append(dict(family=fam,view=view,arch=arch,cut=cfg["cut"],threshold_Ibc=sum(y[tr][t]==2),
                       max_TP_at_budget=low.TP.max() if len(low) else 0,max_precision_083=low.precision_083.max() if len(low) else 0.,
                       feasible_cuts=len(ok),TP=sum(got&(y[tr][t]==2)),FP=sum(got&(y[tr][t]!=2))))
            # Recombine fixed probabilities. Hold stage calibration constant on all four cells.
            for cohort,ix,gs in [("history",tr,["original","dated"]),("later",te,["usable","extra","matched"])]:
                flat=pred[cohort][policy(fam,"flat","stage",view=view)][0]
                soft=pred[cohort][policy(fam,"soft","stage",view=view)][0]
                for group in gs:
                    j=tests[cohort][group]
                    t=y[ix][j]
                    rng=np.random.default_rng(104004)
                    cnt=np.ones((1001,len(t)),np.int16)
                    for k in range(1,len(cnt)):
                        cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
                    a,b=[factors(p[j],"flat") for p in [flat,soft]]
                    v00,v10,v01,v11=[ranks(t,u*v,cnt) for u,v in [(a[0],a[1]),(b[0],a[1]),(a[0],b[1]),(b[0],b[1])]]
                    effects={"cc":.5*((v10-v00)+(v11-v01)),"within":.5*((v01-v00)+(v11-v10)),
                             "interaction":v11-v10-v01+v00,"total":v11-v00}
                    assert np.allclose(effects["cc"]+effects["within"],effects["total"])
                    for contrast,v in effects.items():
                        for k,metric in enumerate(["AP","low"]):
                            mix.append(dict(cohort=cohort,group=group,family=fam,view=view,contrast=contrast,metric=metric,
                              flat=v00[0,k],cc_only=v10[0,k],within_only=v01[0,k],both=v11[0,k],effect=v[0,k],
                              lower=np.quantile(v[1:,k],.025),upper=np.quantile(v[1:,k],.975)))
    pd.concat(front).to_csv(R/"threshold_curves.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(out).to_csv(R/"feasibility.csv",index=False)
    z=pd.DataFrame(mix);z.to_csv(R/"stage_swaps.csv",index=False)
    print(z.query("group in ['original','usable'] and view=='blind' and metric=='AP'")[["group","family","contrast","effect","lower","upper"]].round(4).to_string(index=False))
if __name__=="__main__":main()
