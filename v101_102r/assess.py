"""Historical endpoints, paired uncertainty and all feature interactions."""
from train import *
from score103 import stats
from score102 import ranks
from prospective import GATES,evaluate
from scipy.stats import binomtest
def groups(h):
    o=h.original.values;q=h.Q_D.values
    g=dict(original=o,combined=h.clean.values,dated=h.dated.values,added=~h.dated.values,original_sparse=o&~q,
             sparse=~q,well=q,no_catalogue_z=~h.snapshot_z.gt(0).values,no_neighbour=~h.has_proxy.values,
             neighbour=h.has_proxy.values,old_support=o&h.prior_support.values,additional=~h.prior_support.values,
             early=o&h.era.lt(2021).values,late=o&h.era.ge(2021).values,
             sparse_additions=(~o)&~q)
    for src in sorted(h.source.unique()):g['source_'+src]=(h.source==src).values
    for era in sorted(h.era.unique()):g['year_'+str(era)]=(h.era==era).values
    return g
def metric(y,v):
    p=v[:,:3];d=v[:,3].astype(int)
    if not (d>=0).any():return dict(enrolled=len(y),supported=0,Ibc=sum(y==2),supported_Ibc=0,TP=0,FP=0,coverage=0.,gates=0,passes=False)
    m=stats(y,p,d)[0]
    ok=evaluate(m)
    return dict(**m,gates=sum(ok.values()),passes=all(ok.values()) and m['coverage']==1.)
def outfiles(rep=False):
    return [OUT/(("resample" if rep else "outer")+f"_{i:02}.npz") for i in range(25 if rep else 5)]
def collect(h):
    scores={};seen=[];ledger=[];pars=[]
    for k,path in enumerate(outfiles()):
        with np.load(path) as a:
            assert a["stamp"].item()==B.sha(R/'plan.json')
            tr,ca,th,ix=roles(h,k)
            assert all(np.array_equal(a[s],ids) for s,ids in zip(["train","cal","cut","ids"],[tr,ca,th,ix]))
            seen.extend(ix)
            for name,w in zip(a['names'],a["params"]):
                scores.setdefault(str(name),np.full((len(h),4),np.nan))[ix]=a[name]
                pars.append(dict(key=name,fold=k,temperature_cc_or_direct=1/w[0],temperature_conditional=1/w[1],
                                 cutoff=w[2],infeasible=w[2]>1))
            for pop in D["populations"]:
                t=a[pop+"_train"];w=a[pop+"_weight"]
                assert np.isin(t,tr).all() and (w>0).all()
                for src,g in h.iloc[t].groupby("source").indices.items():
                    ledger.append(dict(fold=k,population=pop,source=src,n=len(g),Ibc=sum(h.truth.values[t[g]]=="Ibc"),
                                weight=w[g].sum(),effective=w[g].sum()**2/(w[g]@w[g])))
    assert sorted(seen)==list(np.flatnonzero(h.clean.values))
    for v in scores.values():assert np.array_equal(np.isfinite(v).all(1),h.clean)
    pd.DataFrame(pars).to_csv(R/"operating_points.csv",index=False)
    pd.DataFrame(ledger).to_csv(R/"source_balance.csv",index=False)
    for item in ['weights','matches']:
        pd.concat([pd.read_csv(OUT/f"outer_{k:02}_{item}.csv").assign(fold=k) for k in range(5)]).to_csv(R/(item+".csv"),index=False)
    return scores
def contrasts():
    return [("original",0,"dated",0),("dated",0,"preserve",0),("preserve",0,"survey",0),
            ("preserve",0,"matched",0),("survey",0,"survey",3)]
def tag(pop,k):return name("lgb",pop,k,0)
def inference(h,y,scores):
    ix=np.flatnonzero(h.clean.values&h.original.values)
    t=y[ix]
    rng=np.random.default_rng(101252)
    cnt=np.ones((1001,len(ix)),np.int16)
    for k in range(1,len(cnt)):cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
    cache={}
    def calc(key):
        if key not in cache:
            a=scores[key][ix]
            r=ranks(t,a[:,2],cnt)
            tp=cnt[:,t==2]@(a[t==2,3]==2).astype(int)
            fp=cnt[:,t!=2]@(a[t!=2,3]==2).astype(int)
            cache[key]=np.column_stack([r,tp/sum(t==2),fp/sum(t!=2)])
        return cache[key]
    rows=[]
    for a,m,b,n in contrasts():
        d=calc(tag(b,n))-calc(tag(a,m))
        for j,c in enumerate(["AP","low","recall","FPR"]):
            l,u=np.quantile(d[1:,j],[.005,.995] if j==0 else [.025,.975])
            rows.append(dict(before=tag(a,m),after=tag(b,n),metric=c,delta=d[0,j],lower=l,upper=u,level=.99 if j==0 else .95))
    pd.DataFrame(rows).to_csv(R/"paired.csv",index=False)
    # Marginal on/off effects and differences of differences, pair the same bootstrap counts throughout.
    bits=2*((np.arange(16)[:,None]>>np.arange(4))&1)-1
    labels=['observer_shape','scatter','distance_luminosity','neighbour']
    allv=np.stack([calc(tag("survey",i)) for i in range(16)])
    res=[]
    for size in range(1,5):
        for use in itertools.combinations(range(4),size):
            d=(np.prod(bits[:,use],1)*2**size/16)@allv.reshape(16,-1)
            d=d.reshape(len(cnt),-1)
            for j,c in enumerate(["AP","low","recall","FPR"]):
                l,u=np.quantile(d[1:,j],[.025,.975])
                res.append(dict(order=size,factors=" x ".join(labels[i] for i in use),metric=c,delta=d[0,j],lower=l,upper=u))
    pd.DataFrame(res).to_csv(R/"effects.csv",index=False)
def refits(h,y):
    out=[]
    for i,f in enumerate(outfiles(True)):
        with np.load(f) as a:
            assert all(np.array_equal(a[key],j) for key,j in zip(['train','cal','cut','ids'],roles(h,i%5,i)))
            u=h.original.values[a["ids"]];t=y[a['ids'][u]]
            met={k:metric(t,a[k][u]) for k in a["names"]}
            for p,j,b,n in contrasts():
                v,w=tag(p,j),tag(b,n)
                out.append(dict(run=i,fold=i%5,before=v,after=w,**{c:met[w][c]-met[v][c] for c in ['AP','recall','low','FPR','loss','balanced']}))
    a=pd.DataFrame(out);a.to_csv(R/'refits.csv',index=False)
    sums=[]
    for (v,w),g in a.groupby(['before','after']):
        for c in ['AP','low','recall','FPR','loss','balanced']:
            x=g[c]
            sums.append(dict(before=v,after=w,metric=c,draws=len(x),median=x.median(),positive=(x>0).sum(),
                             lower=x.quantile(.025),upper=x.quantile(.975)))
    pd.DataFrame(sums).to_csv(R/'refit_summary.csv',index=False)
def main():
    C.verify(R/"plan.json")
    h=read();y=h.truth.map(B.codes).to_numpy(int)
    scores=collect(h)
    out=[]
    for g,j in groups(h).items():
        j=j&h.clean.values
        for k,v in scores.items():
            out.append(dict(key=k,group=g,**metric(y[j],v[j])))
    z=pd.DataFrame(out);z.to_csv(R/"history.csv",index=False)
    print(z[(z.group=="original")&z.key.str.startswith("lgb_")&(z.key.str.endswith("_00_flat")|z.key.isin([tag('survey',m) for m in [1,2,3,4,8,15,16,17]]))][['key','enrolled','Ibc','AP','low','TP','FP','precision_083','balanced','gates']].round(4).to_string(index=False),flush=True)
    print("Numeric and coverage passes",z.query("group=='original'").passes.sum(),flush=True)
    inference(h,y,scores)
    if all(f.exists() for f in outfiles(True)):refits(h,y)
    print("Completed historical comparisons",flush=True)
if __name__=="__main__":main()
