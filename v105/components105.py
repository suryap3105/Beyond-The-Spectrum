"""Post-plan paired stage substitution diagnostics, for interpretation only."""
from math105 import *
from score102 import ranks

def stages(raw,par,fi,pi,route):
    out=[]
    for arch in (0,1):
        i=POL.index((fi,pi,route,arch,2,0,0,0))
        p=predict(raw,arch,2,par[i,:2])
        a=p[:,1]+p[:,2]
        b=np.divide(p[:,2],a,out=np.full_like(a,.5),where=a>0)
        out.append((a,b))
    (a0,b0),(a1,b1)=out
    return np.column_stack([a0*b0,a1*b0,a0*b1,a1*b1])
def decomposition(v):
    a,b,c,d=v.T
    vals=np.array([.5*((b-a)+(d-c)),.5*((c-a)+(d-b)),d-b-c+a,d-a]).T
    assert np.allclose(vals[:,0]+vals[:,1],vals[:,3])
    return vals
def matrix_set(names,h):
    yparts=[];positions=[]
    for name in names:
        with np.load(CACHE/(name+".npz")) as bank,np.load(F/(name+".npz")) as result:
            idx=result["ids"]
            raw=bank["scores"][:,:,:,-len(idx):]
            par=result["pars"]
            yparts.append(np.stack([stages(raw[f,p,r],par,f,p,r) for f,p,r in product(range(2),range(3),range(2))]))
            positions.append(idx)
    return np.concatenate(yparts,axis=1),np.concatenate(positions)
def main():
    h,x,y,tr,te,f,s=layout()
    rows=[];interval=[]
    for mask in [-1]+list(range(131)):
        names=[f"outer_{k:03}" for k in range(5)] if mask<0 else [f"screen_{mask:03}"]
        scores,idx=matrix_set(names,h)
        assert np.all(y[idx]>=0)
        for group,j in zip(SUB,masks(h,idx)):
            if group not in ("original","dated","matched","extra","sparse"):continue
            t=y[idx][j]
            if not sum(t==2):continue
            if mask<0 and group=="original":
                rng=np.random.default_rng(105052)
                cnt=np.ones((1001,len(t)),np.int16)
                for k in range(1,len(cnt)):cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
            for z,(fi,pi,r) in enumerate(product(range(2),range(3),range(2))):
                ident=dict(mask=mask,group=group,family=D["families"][fi],population=D["populations"][pi],route=D["routes"][r])
                trial=scores[z,j]
                vals=np.array([B.curve(t,v) for v in trial.T])
                for k,m in [(0,"AP"),(2,"low")]:
                    base=vals[:,k]
                    cc,within,interaction,total=decomposition(base[None,:])[0]
                    rows.append(dict(**ident,metric=m,flat=base[0],cc_only=base[1],within_only=base[2],soft=base[3],
                                cc=cc,within=within,interaction=interaction,total=total))
                if mask<0 and group=="original":
                    vals=np.stack([ranks(t,v,cnt)[:,0] for v in trial.T],axis=1)
                    for term,dist in zip(["cc","within","interaction","total"],decomposition(vals).T):
                        interval.append(dict(**ident,term=term,effect=dist[0],lower=np.quantile(dist[1:],.025),upper=np.quantile(dist[1:],.975)))
        if mask%32==0:print("Stage audit",mask,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(R/"stage_swaps.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(interval).to_csv(R/"stage_intervals.csv",index=False)
    print(pd.DataFrame(interval).query("population=='preserve' and route=='pool'").round(4).to_string(index=False))
if __name__=="__main__":main()
