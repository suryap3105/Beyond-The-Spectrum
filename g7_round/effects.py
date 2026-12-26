"""Conditional fixed-queue parent bootstrap. Row zero uses observed weights."""
import numpy as np
import pandas as pd
from d1 import par,rate

def draws(w,group,by,rng):
    a=w[w[group]]
    weights=np.ones((par['bootstrap']+1,len(a)),dtype=np.float64)
    loc=a.groupby(by).indices
    for key,idx in loc.items():
        n=len(idx)
        weights[1:,idx]=rng.multinomial(n,np.ones(n)/n,size=len(weights)-1)
    return a,weights,loc

def summary(x,name):
    v=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(v,par['quantiles']) if len(v) else [np.nan,np.nan]
    return {name:x[0],name+'_lo':lo,name+'_hi':hi,name+'_valid':len(v)}

def stats(a,wa,c,prefix):
    v=a[c].to_numpy(dtype=float)
    t=np.where(np.isfinite(v))[0]
    t=t[np.argsort(v[t])]
    out={prefix+'missing_'+k:x for k,x in rate(len(a)-len(t),len(a)).items()}
    out[prefix+'finite']=len(t)
    med=np.full(len(wa),np.nan)
    if len(t):
        cs=wa[:,t].cumsum(axis=1)
        size=cs[:,-1].astype(int)
        ix=np.where(size>0)[0]
        med[ix]=0
        for x in [size//2,(size-1)//2]:
            med[ix]+=v[t[(cs[ix]>x[ix,None]).argmax(axis=1)]]/2
        out[prefix+'min']=v[t[0]]
        out[prefix+'max']=v[t[-1]]
    out.update(summary(med,prefix+'median'))
    return out,med

def effect(aa,bb,c):
    a,wa,la=aa
    b,wb,lb=bb
    x,y=a[c].to_numpy(dtype=float),b[c].to_numpy(dtype=float)
    num=np.zeros(len(wa))
    den=np.zeros(len(wa))
    na=nb=ties=0
    years=set()
    for g in sorted(la.keys() & lb.keys()):
        i,j=la[g],lb[g]
        i=i[np.isfinite(x[i])]
        j=j[np.isfinite(y[j])]
        if not len(i) or not len(j):continue
        years.add(int(g[0] if isinstance(g,tuple) else g))
        na+=len(i)
        nb+=len(j)
        cmp=np.sign(x[i,None]-y[j])
        ties+=int((cmp==0).sum())
        wi,wj=wa[:,i],wb[:,j]
        num+=((wi@cmp)*wj).sum(axis=1)
        den+=wi.sum(axis=1)*wj.sum(axis=1)
    eff=np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
    return dict(n_a=na,n_b=nb,years=len(years),comparable_pairs=int(den[0]),tied_pairs=ties,
                **summary(eff,'effect'))

def main(w,cols):
    res=[]
    rng=np.random.default_rng(par['seed'])
    for left,right in [('lost','control'),('sel_ia','hit'),('sel_ia','lost')]:
        print('Contrasts',left,right,flush=True)
        for by in [['year'],['year','sparse']]:
            aa,bb=[draws(w,k,by,rng) for k in [left,right]]
            for c in cols+['n','span_days','median_gap_days','max_gap_days','band_count','P0']:
                item=dict(first=left,second=right,conditional_on='+'.join(by),feature=c,
                    domain='physical' if c in cols else ('output' if c=='P0' else 'cadence'))
                for side,(a,wa,_) in zip(['a_','b_'],[aa,bb]):
                    t,_=stats(a,wa,c,side)
                    item.update(t)
                item.update(effect(aa,bb,c))
                item['eligible_summary']=item['years']>=2 and min(item['n_a'],item['n_b'])>=10
                res.append(item)
    ranks=pd.DataFrame(res)
    ranks['abs_effect']=ranks.effect.abs()
    return ranks.sort_values(['first','second','conditional_on','domain','eligible_summary','abs_effect','feature'],
                          ascending=[True,True,True,True,False,False,True])
