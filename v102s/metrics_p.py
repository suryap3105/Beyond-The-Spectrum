import itertools
from train_p import *
from scipy.stats import binomtest

def draws(y,preds,grp,cohort,keys,all_effects,tags=TAGS,factors=FACTORS,filename='effects.csv'):
    # Use the same supported scores to compare ranks. Retain every Ibc for the policy's recall.
    m=grp&(preds[keys[0]][:,3]>=0)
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
        delta=v[name]-v[keys[0]]
        for j,c in enumerate(fields):
            l,u=np.quantile(delta[1:,j],[.005,.995] if j==0 else [.025,.975])
            rows.append(dict(group=cohort,reference=keys[0],key=name,metric=c,delta=delta[0,j],lower=l,upper=u,level=.99 if j==0 else .95))
    if all_effects:
        bits=2*((np.arange(16)[:,None]>>np.arange(4))&1)-1
        allv=np.stack([v[tags[i]] for i in range(16)])
        tests=[];names=[]
        for size in range(1,5):
            for comb in itertools.combinations(range(4),size):
                d=(np.prod(bits[:,comb],1)*2**size/16)@allv.reshape(16,-1)
                tests.append(d.reshape(len(cnt),-1))
                names.append(' x '.join(factors[i] for i in comb))
        ap=np.stack(tests[:15])[:,:,0]
        sigma=ap[:,1:].std(axis=1,ddof=1)
        q=np.quantile(np.max(np.abs((ap[:,1:]-ap[:,:1])/np.maximum(sigma[:,None],1.e-12)),axis=0),.95)
        result=[]
        for i,(name,test) in enumerate(zip(names,tests)):
            for j,field in enumerate(fields):
                l,u=np.quantile(test[1:,j],[.025,.975])
                width=q*sigma[i] if i<15 and j==0 else np.nan
                result.append(dict(factors=name,metric=field,delta=test[0,j],lower=l,upper=u,sim_lower=test[0,j]-width,sim_upper=test[0,j]+width))
        pd.DataFrame(result).to_csv(R/filename,index=False)
    return rows

def bounds(y,arr):
    good=arr[:,3]>=0
    if not (y[good]==2).any() or not (y[good]!=2).any():return {}
    p=arr[good,2]
    j=np.argsort(-p,kind='stable');end=np.r_[np.diff(p[j])!=0,True]
    tp=np.cumsum(y[good][j]==2)[end];fp=np.cumsum(y[good][j]!=2)[end]
    rec=tp/sum(y==2);fpr=fp/sum(y!=2)
    pr=.083*rec/(.083*rec+.917*fpr)
    return dict(max_recall_both=np.max(rec[(fpr<=.04)&(pr>=.70)],initial=0),min_fpr_60=np.min(fpr[rec>=.60],initial=np.inf),
                max_std_precision_60=np.max(pr[rec>=.60],initial=0))
def evaluate_frame(name,h,y,preds,groups):
    rows=[];gates=[];errors=[]
    for grp,m in groups.items():
        t=y[m]
        assert (t>=0).all()
        for tag,v in preds.items():
            x=v[m]
            me=metric(t,x)
            if 'AP' in me:
                passed=evaluate(me)
                for k,(threshold,direction) in GATES.items():gates.append(dict(group=grp,key=tag,gate=k,value=me[k],threshold=threshold,passed=passed[k]))
            n=me['TP']+me['FP']
            ci=binomtest(me['TP'],n).proportion_ci() if n else (np.nan,np.nan)
            rows.append(dict(group=grp,key=tag,**me,**bounds(t,x),calls=n,raw_precision_lower=ci[0],raw_precision_upper=ci[1]))
            if tag in CHECK+['pair_no_limits','F0_then_full','F0'] and grp in ('original','sparse','combined','enrolled','held'):
                for typ in np.unique(h.subtype.values[m].astype(str)):
                    a=h.subtype.values[m].astype(str)==typ
                    errors.append(dict(group=grp,key=tag,subtype=typ,parents=sum(a),Ibc=sum(t[a]==2),Ia_calls=sum(x[a,3]==0),II_calls=sum(x[a,3]==1),
                                       Ibc_calls=sum(x[a,3]==2),rejected=sum(x[a,3]<0)))
    df0=pd.DataFrame(rows)
    for key,tbl in [('metrics',df0),('gates',pd.DataFrame(gates)),('errors',pd.DataFrame(errors))]:tbl.to_csv(R/(name+'_'+key+'.csv'),index=False)
    return df0
