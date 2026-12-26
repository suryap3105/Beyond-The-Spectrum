import itertools
from balance import *
from scipy.stats import binomtest
FACTORS=['transport','balance','thin']
def draws(y,preds,grp,cohort,keys,all_effects):
    # Use the same supported scores to compare ranks. Retain every Ibc for the policy's recall.
    m=grp&(preds['uniform'][:,3]>=0)
    y0=y[grp];t=y[m]
    cnt=np.ones((1001,len(t)),np.int16)
    full=np.ones((1001,len(y0)),np.int16)
    rng=np.random.default_rng(102204)
    for k in range(1,len(cnt)):
        cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
        full[k]=np.bincount(B.resample(rng,y0,np.arange(len(y0))),minlength=len(y0))
    fields=['AP','low','recall','FPR','loss','balanced','ECE']
    def vector(v):
        assert np.all(v[m,3]>=0)
        scores=v[m,:3];d=v[grp,3]
        r=ranks(t,scores[:,2],cnt)
        tp=full[:,y0==2]@(d[y0==2]==2).astype(int)
        fp=full[:,y0!=2]@(d[y0!=2]==2).astype(int)
        loss=-np.log(scores[np.arange(len(t)),t].clip(1e-12))
        bal=loss/(3*np.bincount(t)[t])
        ece=np.zeros(len(cnt))
        bins=(scores[:,2]*10).astype(int).clip(0,9)
        err=scores[:,2]-(t==2)
        for b in np.unique(bins):
            ix=bins==b
            ece+=np.abs(cnt[:,ix]@err[ix])/len(t)
        return np.column_stack([r,tp/sum(y0==2),fp/sum(y0!=2),cnt@loss/len(t),cnt@bal,ece])
    v={k:vector(preds[k]) for k in keys}
    rows=[]
    for name in keys[1:]:
        delta=v[name]-v['uniform']
        for j,c in enumerate(fields):
            l,u=np.quantile(delta[1:,j],[.005,.995] if j==0 else [.025,.975])
            rows.append(dict(group=cohort,reference='uniform',key=name,metric=c,delta=delta[0,j],lower=l,upper=u,level=.99 if j==0 else .95))
    if all_effects:
        bits=2*((np.arange(8)[:,None]>>np.arange(3))&1)-1
        allv=np.stack([v[TAGS[i]] for i in range(8)])
        tests=[];names=[]
        for size in range(1,4):
            for comb in itertools.combinations(range(3),size):
                d=(np.prod(bits[:,comb],1)*2**size/8)@allv.reshape(8,-1)
                tests.append(d.reshape(len(cnt),-1))
                names.append(' x '.join(FACTORS[i] for i in comb))
        ap=np.stack(tests[:7])[:,:,0]
        sigma=ap[:,1:].std(axis=1,ddof=1)
        q=np.quantile(np.max(np.abs((ap[:,1:]-ap[:,:1])/np.maximum(sigma[:,None],1.e-12)),axis=0),.95)
        result=[]
        for i,(name,test) in enumerate(zip(names,tests)):
            for j,field in enumerate(fields):
                l,u=np.quantile(test[1:,j],[.025,.975])
                width=q*sigma[i] if i<7 and j==0 else np.nan
                result.append(dict(factors=name,metric=field,delta=test[0,j],lower=l,upper=u,sim_lower=test[0,j]-width,sim_upper=test[0,j]+width))
        pd.DataFrame(result).to_csv(R/'effects.csv',index=False)
    return rows
