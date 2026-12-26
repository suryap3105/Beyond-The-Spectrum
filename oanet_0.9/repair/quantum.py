"""Nested distillation on development years. All arms use the same teacher draws."""
import itertools,json
from repair.common import *
from audit.quantum import PAIRS,BITS,PHASE,states,explain
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

names=['entangled','product','radial','laplace']
configs=list(itertools.product(['clip','tanh','reduced'],[0,1],[False,True],[.03,.3]))
cols=sum(map(list,PAIRS.values()),[])
def encode_pair(x,z,mode):
    med=x.median().fillna(0)
    scale=(x.quantile(.75)-x.quantile(.25)).replace(0,1).fillna(1)
    def trans(t):
        a=((t-med)/scale).to_numpy(float)
        a=.45*np.clip(a,-2,2) if mode=='clip' else .95*np.tanh(.6*a)
        a=np.nan_to_num(a,nan=-1.35).reshape(-1,6,2)
        if mode=='reduced':a[:,:,1]=0
        return a
    return trans(x),trans(z)

def chain(x):
    # Independent state construction with open edges 0–1 through 4–5.
    u,v=x[:,:,0],x[:,:,1]
    a=(np.pi/2+u[:,None,:])/2
    signs=(-1.)**(BITS[:,1:]*BITS[:,:-1]).sum(1)
    h=np.where(BITS,np.sin(a),np.cos(a)).prod(2)*PHASE*signs
    for j in range(6):
        l=np.where(BITS[:,j]==0)[0]
        r=l+(1<<j)
        c,s=np.cos(v[:,j,None]/2),np.sin(v[:,j,None]/2)
        h[:,l],h[:,r]=c*h[:,l]-s*h[:,r],s*h[:,l]+c*h[:,r]
    np.testing.assert_allclose((abs(h)**2).sum(1),1,atol=1e-12,rtol=0)
    return h

def kernel(x,method,alt):
    if method in ['product','entangled']:
        def embed(t):
            if method=='product':return states(t*(1.4 if alt else 1),False)
            return chain(t) if alt else states(t)
        ref=embed(x)
        return lambda t:abs(embed(t)@ref.T.conj())**2
    metric='sqeuclidean' if method=='radial' else 'cityblock'
    return lambda t:np.exp(-cdist(t.reshape(len(t),-1),x.reshape(len(x),-1),metric)/(1.5 if alt else 4))

def fit(a,b,method,config,check=False):
    mode,alt,center,reg=config
    x,z=encode_pair(a[cols],b[cols],mode)
    y=a.teacher.to_numpy()
    k=kernel(x,method,alt)
    raw=k(x)
    np.testing.assert_allclose(np.diag(raw),1,atol=1e-12,rtol=0)
    def adjust(m):
        return m-m.mean(1,keepdims=True)-raw.mean(0)+raw.mean() if center else m
    K=adjust(raw)
    alpha=solve(K+reg*np.eye(len(x)),y-y.mean(),assume_a='pos')
    pred=lambda t:y.mean()+adjust(k(t))@alpha
    if not check:return pred(z)
    eig=np.linalg.eigvalsh(K)
    assert eig.min()>-1e-8
    return pred,z,dict(min_eigen=eig.min(),condition=(eig.max()+reg)/(eig.min()+reg),
            duplicate_inputs=len(x)-len(np.unique(x.reshape(len(x),-1),axis=0)))
def summary(g):
    d=g.error_pp.to_numpy()
    base=((100*g.teacher-100*g.teacher.mean())**2).sum()
    return dict(n=len(g),mae=np.abs(d).mean(),rmse=np.mean(d*d)**.5,max_abs=max(abs(d)),
                median_abs=np.median(abs(d)),r2=1-(d*d).sum()/base if base>1e-12 else None,
                out_of_range=int(((g.pred<0)|(g.pred>1)).sum()))
def main():
    assert BITS.shape==(64,6) and len(np.unique(BITS,axis=0))==64
    v=pd.read_parquet('data/views.parquet')
    v=v[v.view=='base'].set_index('parent')[cols]
    rows=[];grid=[];comparisons=[];check=[];subsets=[];sizes=[];groups=[];phis=[]
    for s in ['ATLAS','ZTF']:
        def load(i):
            d=pd.read_csv(Q/f'{s}_{i}.csv',index_col='parent').join(v,validate='1:1')
            return d[d.role=='train'],d[d.role=='validation']
        inner=[load(i) for i in range(3)]
        a,b=load(3)
        assert all(set(u.index)|set(w.index)==set(a.index) for u,w in inner)
        assert a.index.intersection(b.index).empty
        preds={'constant':np.full(len(b),a.teacher.mean())}
        chosen={}
        for method in names:
            loss=[]
            for config in configs:
                errors=np.concatenate([abs(fit(u,w,method,config)-w.teacher.values) for u,w in inner])
                loss.append(errors.mean())
                grid.append(dict(survey=s,method=method,config=str(config),inner_mae_pp=errors.mean()*100))
            cfg=chosen[method]=configs[np.argmin(loss)]
            pred,z,diagnostic=fit(a,b,method,cfg,True)
            ref,score,phi=explain(pred,z)
            preds[method]=score
            check.append(dict(survey=s,method=method,config=str(cfg),coalitions=len(BITS),
                         max_additivity_residual=max(abs(phi.sum(1)+ref-score)),**diagnostic))
            phis.append(pd.DataFrame(phi,columns=list(PAIRS),index=b.index).assign(method=method,survey=s,reference=ref,score=score).reset_index())
            print(s,method,cfg,flush=True)
        for method,y in preds.items():
            d=b[['teacher','selected','votes']].copy()
            d['pred']=y
            d['error_pp']=100*(y-d.teacher)
            d['survey'],d['method']=s,method
            rows.append(d.reset_index())
            for name,mask in dict(all=d.votes>=0,selected=d.selected==True,unselected=d.selected==False,
                stable=d.votes.isin([0,5]),unstable=~d.votes.isin([0,5])).items():
                if mask.any():subsets.append(dict(survey=s,method=method,subset=name,**summary(d[mask])))
            for grp,pair in PAIRS.items():
                for state,subset in d.groupby(b[list(pair)].notna().all(axis=1)):
                    groups.append(dict(survey=s,method=method,group=grp,both_measured=state,**summary(subset)))
        for seed in SEEDS:
            order=np.random.default_rng(seed).permutation(len(a))
            for frac in [.5,.8]:
                train=a.iloc[order[:int(frac*len(a))]]
                for method,cfg in chosen.items():
                    sizes.append(dict(survey=s,seed=seed,n=len(train),method=method,
                        mae_pp=100*abs(fit(train,b,method,cfg)-b.teacher).mean()))
        y=b.teacher.values
        ix=np.random.default_rng(901).integers(len(b),size=(4000,len(b)))
        for method in ['entangled','product','radial','laplace']:
            for base in ['constant','radial','laplace','product']:
                if method==base:continue
                gain=100*(abs(preds[base]-y)-abs(preds[method]-y))
                dist=gain[ix].mean(1)
                lo,hi=np.quantile(dist,[.025,.975])
                comparisons.append(dict(survey=s,method=method,reference=base,mae_reduction_pp=gain.mean(),lo=lo,hi=hi,
                    p=(1+(abs(dist-gain.mean())>=abs(gain.mean())).sum())/4001))
    tests=pd.DataFrame(comparisons)
    tests['holm']=multipletests(tests.p,method='holm')[1]
    for file,records in dict(tuning=grid,metrics=subsets,group_errors=groups,paired=tests,validation=check,
            sample_sensitivity=sizes,case_errors=pd.concat(rows),shapley=pd.concat(phis)).items():
        save(pd.DataFrame(records),Q/(file+'.csv'))
    print(pd.DataFrame(subsets).query("subset=='all'").to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
