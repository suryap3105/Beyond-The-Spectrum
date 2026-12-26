"""Secondary historical diagnostics on the frozen outer scores. These never select a later model."""
from select105 import *
from score103 import stats
def main():
    locked(R/"plan.json")
    h,x,y,tr,te,f,side=layout()
    arrays=[];log=[]
    for k in range(5):
        bn=f"outer_{k:03}.npz"
        with np.load(F/bn) as result,np.load(CACHE/bn) as bank:
            chosen=int(result["chosen"])
            ref=int(result["reference"])
            i=POL.index(POL[chosen][:-1]+(0,))
            all_ids=np.flatnonzero(np.array(POL)[:,-1]==0)
            top=int(all_ids[choice(result["inner"][all_ids,None,:])[0]])
            ix=result["ids"];raw=bank["scores"][:,:,:,-len(ix):];par=result["pars"]
            for name,code1 in [("diagnostic",chosen),("same_without_rejection",i),("full_coverage_only",top),("control",ref)]:
                p,d=apply(raw,code1,par[code1],h.Q_D.values[ix])
                out=pd.DataFrame(p,columns=B.CL)
                out["id"]=ix;out["d"]=d;out["strategy"]=name
                arrays.append(out)
                log.append(dict(fold=k,strategy=name,policy_id=code1,policy=code(code1)))
    results=pd.concat(arrays,ignore_index=True)
    records=[];stage=[]
    keep=results[results.strategy=="diagnostic"].set_index("id").loc[tr].d.values>=0
    for name,v in results.groupby("strategy"):
        q=v.set_index("id").loc[tr]
        p=q[B.CL].values;d=q.d.values;t=y[tr]
        if name!="diagnostic":assert (d>=0).all()
        for group,j in list(zip(SUB,masks(h,tr)))+[("common_original",keep&h.original.values[tr])]:
            m=stats(t[j],p[j],d[j])[0]
            records.append(dict(strategy=name,group=group,**m,Ibc_coverage=m["supported_Ibc"]/m["Ibc"]))
            stage.append(dict(strategy=name,group=group,missed_as_Ia=sum(j&(t==2)&(d==0)),
                 missed_as_II=sum(j&(t==2)&(d==1)),abstain_Ibc=sum(j&(t==2)&(d<0)),
                 ranked_Ibc_first_missed=sum(j&(t==2)&(d>=0)&(d!=2)&(p.argmax(1)==2)),
                 FP_Ia=sum(j&(t==0)&(d==2)),FP_II=sum(j&(t==1)&(d==2))))
    pd.DataFrame(log).to_csv(R/"retention_choices.csv",index=False)
    frame=pd.DataFrame(records)
    frame.to_csv(R/"retention.csv",index=False)
    pd.DataFrame(stage).to_csv(R/"errors.csv",index=False)
    print(frame.query("group=='original'")[["strategy","supported","supported_Ibc","TP","FP","recall","AP","low","loss","balanced"]].round(4).to_string(index=False),flush=True)
if __name__=="__main__":main()
