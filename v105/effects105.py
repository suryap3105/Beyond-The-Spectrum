"""Factorial effects, multiplicity adjustment and training ledger. Historical rows only."""
from select105 import *
from score102 import ranks
from scipy.stats import norm
import gzip,warnings
def axis():
    bits=((np.arange(128)[:,None]>>np.arange(7))&1).astype(int)
    return bits
def transform():
    bits=axis()
    design=bits*2-1
    names=C.BLOCKS
    out=[];titles=[]
    for i in range(7):
        out.append(2.*design[:,i]/128)
        titles.append(("main",names[i],""))
    for i,j in combinations(range(7),2):
        out.append(4.*design[:,i]*design[:,j]/128)
        titles.append(("interaction",names[i],names[j]))
    return np.array(out),titles
def bootstrap(h,y):
    trans,titles=transform()
    families=[];seeds=[];first=None
    for fam in range(2):
        estimates=[]
        anchor=reference(fam)
        for mask in range(128):
            path=f"screen_{mask:03}.npz"
            with np.load(CACHE/path,allow_pickle=False) as saved,np.load(F/path,allow_pickle=False) as fit:
                idx=saved["idx"];nc,nt,_,nv=saved["sizes"]
                j=h.original.values[idx[-nv:]]
                ids=idx[-nv:][j]
                if first is None:
                    first=ids
                    t=y[first]
                    cnt=np.ones((1001,len(t)),np.int16)
                    rng=np.random.default_rng(105050)
                    for k in range(1,len(cnt)):cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
                assert np.array_equal(ids,first)
                pars=fit["pars"][anchor]
                raw=saved["scores"][fam,2,0,-nv:][j]
                p=predict(raw,0,1,pars[:2])
                v=ranks(t,p[:,2],cnt)
                assert np.isclose(fit["metrics"][anchor,0,I["AP"]],v[0,0])
                estimates.append(v[:,0])
                if fam==0:
                    seeds.append(dict(mask=mask,seed=0,AP=v[0,0]))
                    for k,raw1 in enumerate(saved["extra"],1):
                        w=fitcal(raw1[:nc],y[idx[:nc]],np.ones(nc,bool),0,1)
                        pp=predict(raw1[-nv:][j],0,1,w)
                        seeds.append(dict(mask=mask,seed=k,AP=B.curve(t,pp[:,2])[0]))
        families.append(np.stack(estimates).T@trans.T)
        print("Parent resampling",D["families"][fam],flush=True)
    scores=np.column_stack(families)
    effect=scores[0]
    rep=scores[1:]
    sd=rep.std(0,ddof=1)
    denom=np.maximum(sd,1.e-12)
    mx=np.max(np.abs((rep-effect)/denom),axis=1)
    critical=np.quantile(mx,.95)
    rows=[]
    for k,(kind,left,right) in enumerate(titles*2):
        z=abs(effect[k])/denom[k]
        p=(1+sum(mx>=z))/(1+len(mx))
        rows.append(dict(family=D["families"][k//28],contrast=kind,first=left,second=right,delta=effect[k],se=sd[k],
                lower=np.quantile(rep[:,k],.025),upper=np.quantile(rep[:,k],.975),
                simultaneous_lower=effect[k]-critical*sd[k],simultaneous_upper=effect[k]+critical*sd[k],
                adjusted_p=p,clears=p<=.05,n=len(t),Ibc=sum(t==2)))
    df=pd.DataFrame(rows);df.to_csv(R/"feature_inference.csv",index=False)
    st=pd.DataFrame(seeds).pivot(index="seed",columns="mask",values="AP")
    se=st.values@trans.T
    pd.DataFrame([dict(contrast=a,first=b,second=c,seed0=se[0,i],seed1=se[1,i],seed2=se[2,i],
           same_sign=bool((se[:,i]>0).all() or (se[:,i]<0).all())) for i,(a,b,c) in enumerate(titles)]).to_csv(R/"seed_checks.csv",index=False)
    np.savez_compressed(R/"feature_draws.npz",effects=scores,parents=h.index[first].to_numpy(str))
    print(df.query("contrast=='main'")[["family","first","delta","simultaneous_lower","simultaneous_upper","adjusted_p"]].round(4).to_string(index=False),flush=True)
def marginal(matrix,fields,pop):
    # For each metric every compatible cell has the same design weight.
    n=128*len(POL)
    factors=np.column_stack([np.repeat(axis(),len(POL),axis=0),np.tile(np.asarray(POL),(128,1))])
    names=C.BLOCKS+COLUMNS
    levels=[["off","on"]]*7+[D[v] for v in LEVELS]
    vals=matrix.reshape(n,len(fields))
    assert np.isfinite(vals).all(),(pop,[fields[i] for i in range(len(fields)) if not np.isfinite(vals[:,i]).all()])
    results=[]
    def add(i,a,j,b,s):
        results.append(dict(group=pop,first=names[i],level=levels[i][a],ref=levels[i][0],
                   second=names[j] if j>=0 else "",second_level=levels[j][b] if j>=0 else "",
                   second_ref=levels[j][0] if j>=0 else "",**dict(zip(fields,s))))
    for i,n1 in enumerate(levels):
        for j in range(-1,i):
            n2=levels[j] if j>=0 else [""]
            code1=factors[:,i]*len(n2)+(factors[:,j] if j>=0 else 0)
            means=np.stack([np.bincount(code1,weights=v) for v in vals.T],axis=1)/np.bincount(code1)[:,None]
            means=means.reshape(len(n1),len(n2),-1)
            for a in range(1,len(n1)):
                if j==-1:add(i,a,j,0,means[a,0]-means[0,0])
                else:
                    for b in range(1,len(n2)):add(i,a,j,b,means[a,b]-means[a,0]-means[0,b]+means[0,0])
    return results
def collect():
    policy=pd.read_csv(R/"policies.csv")
    identical=[];ledger=[];cells=[];summaries=[];refs=[]
    tables=[]
    for mode,count in [("screen",131),("outer",5),("boot",25)]:
        for k in range(count):
            name=f"{mode}_{k:03}.npz"
            with np.load(F/name,allow_pickle=False) as a,np.load(CACHE/name,allow_pickle=False) as raw:
                assert a["bank_hash"].item()==B.sha(CACHE/name)
                for fi,pi,b,n,ia,ii,ibc,borrow in raw["log"]:
                    ledger.append(dict(mode=mode,run=k,family=D["families"][fi],population=D["populations"][pi],
                        branch=["sparse","well","pool"][b],n=n,Ia=ia,II=ii,Ibc=ibc,pooled_fallback=borrow,new_fits=4*(1-borrow),
                        seed=raw["seed"].item(),training_digest=hashlib.sha256(raw["training"].tobytes()).hexdigest()))
                if mode!="screen":continue
                v=a["metrics"];w=a["pars"]
                if k<128:tables.append(v)
                none=(w[:,2:4]>1).all(1)
                ac=qualify(v[:,0])
                cells.append(dict(mask=k,groups=desc(k),planned=len(POL),scored=len(v),meets_numeric_and_coverage=sum(ac),
                    no_positive_cutoff=sum(none),local_borrow_one_or_more=sum(w[:,4:].sum(1)>0),
                    eligible_V11=False,role="archive" if k!=130 else "compact control"))
                for fi in range(2):
                    for g,title in enumerate(SUB):
                        refs.append(dict(mask=k,groups=desc(k),family=D["families"][fi],group=title,
                                **dict(zip(METRICS,v[reference(fi),g]))))
                frame=pd.DataFrame(v[:,0],columns=METRICS)
                frame.insert(0,"policy_id",policy.id)
                frame.insert(0,"mask",k)
                frame["no_positive_cutoff"]=none
                frame["passes_numeric_and_coverage"]=ac
                summaries.append(frame)
    fit=pd.DataFrame(ledger)
    fit.to_csv(R/"training_ledger.csv",index=False)
    pd.DataFrame(cells).to_csv(R/"coverage_ledger.csv",index=False)
    pd.DataFrame(refs).to_csv(R/"anchors.csv",index=False)
    pd.concat(summaries,ignore_index=True).to_csv(R/"compact_grid.csv.gz",index=False,float_format="%.9g",compression={"method":"gzip","compresslevel":2,"mtime":0})
    # Balanced margins including operating point and no-call frequency. Exclude undefined precision.
    fields=["AP","low","recall","FPR","macro_F1","loss","balanced","brier","ECE","coverage","abstained_Ibc"]
    result=[]
    for gn in [0,1,3,4,5]:
        z=np.stack([t[:,gn,:][:,[I[k] for k in fields]] for t in tables])
        if not np.isfinite(z).all():
            # Undefined scores in a small retained slice are not set to zero.
            valid=np.isfinite(z).all(axis=(0,1))
            names=[k for k,on in zip(fields,valid) if on]
            z=z[:,:,valid]
        else:names=fields
        if names:result.extend(marginal(z,names,SUB[gn]))
    pd.DataFrame(result).to_csv(R/"factor_effects.csv",index=False)
    print("Actual fits from banks",fit.new_fits.sum(),"plus 256 anchor repeats",flush=True)
def main():
    locked(R/"plan.json")
    h,x,y,tr,te,f,s=layout()
    bootstrap(h,y)
    collect()
if __name__=="__main__":main()
