"""Post-outcome comparison using equal, parent-level tree budgets and OOF calibration."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit,expit
from sklearn.tree import ExtraTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMClassifier
from joblib import Parallel,delayed,parallel_config
from models import matrices

OUT=Path('output/revision')
TMP=Path('tmp')
ARMS=['Curve','Dual','Shape','Joint','Observation','GBCurve','GBJoint']
def scorelog(p): return logit(np.clip(p,.001,.999)).reshape(-1,1)
def get_inputs():
    p,v=matrices()
    v=v.loc[v.view=='base']
    extra=[pd.read_parquet(TMP/f'extra_{s}.parquet') for s in ['ATLAS','ZTF']]
    d=pd.concat([v]+extra,ignore_index=True)
    assert not d.duplicated(['parent','view']).any()
    return p,d
def cube(d,train,test):
    X=d.set_index(['view','parent'])
    X=X.loc[pd.MultiIndex.from_product([['base','aug0','aug1','aug2','aug3'],train])]
    cols=[c for c in X if c.startswith(('v_','obs_','shape_'))]
    A=X[cols].to_numpy(float)
    B=test[cols].to_numpy(float)
    return A.reshape(5,len(train),-1),B,np.array([c.split('_')[0] for c in cols])
def prepare(a,b,tags):
    # Compute fill values using only in-fold parents, including their augmented views.
    X=a.reshape(-1,len(tags))
    use=np.isfinite(X).any(axis=0)
    med=np.nanmedian(X[:,use],axis=0)
    def encode(v):
        v=v[...,use]
        return np.concatenate([np.where(np.isnan(v),med,v),np.isnan(v)],axis=-1).astype('float32')
    A=encode(a);B=encode(b)
    tags=np.tile(tags[use],2)
    return {arm:(np.ascontiguousarray(A[:,:,ix]),np.ascontiguousarray(B[:,ix])) for arm,ix in
        [('Curve',tags=='v'),('Joint',tags!='v'),('Shape',tags=='shape'),('Observation',tags=='obs')]}
def forest(a,b,tags,labels,seed=1103,trees=320,weights=None,mini=False):
    rng=np.random.default_rng(seed)
    views=rng.integers(0,5,(trees,len(labels)))
    seeds=rng.integers(1,2**30,trees)
    data=prepare(a,b,tags)
    preds={}
    for arm,(x,t) in data.items():
        if mini and arm=='Observation':continue
        p=np.zeros((trees,len(t)))
        for i in range(trees):
            if mini and arm=='Joint' and i%2:continue
            if mini and arm=='Shape' and not i%2:continue
            model=ExtraTreeClassifier(min_samples_leaf=3,max_features='sqrt',random_state=int(seeds[i]))
            model.fit(x[views[i],np.arange(len(labels))],labels,sample_weight=weights)
            p[i]=model.predict_proba(t)[:,list(model.classes_).index('Ibc')]
        preds[arm]=p.mean(0)
        if arm=='Shape':preds['Dual']=half+p[1::2].sum(0)/trees
        if arm=='Joint':half=p[::2].sum(0)/trees
        if arm in ('Joint','Curve') and not mini:
            q=[]
            for j in range(5):
                model=LGBMClassifier(n_estimators=100,num_leaves=7,learning_rate=.04,min_child_samples=12,
                    n_jobs=1,random_state=seed+j,verbosity=-1,deterministic=True,force_col_wise=True)
                model.fit(x[j],labels)
                q.append(model.booster_.predict(t,num_threads=1)[:,list(model.classes_).index('Ibc')])
            preds['GB'+arm]=np.mean(q,axis=0)
    return pd.DataFrame(preds)

def fold_predict(a,tags,y,train,val):
    return val,forest(a[:,train],a[0,val],tags,y[train])
def draw_refit(a,b,tags,y,q,seed):
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(y),np.ones(len(y))/len(y))
    use=counts>0
    pred=forest(a[:,use],b,tags,y[use],seed=seed,trees=64,weights=counts[use],mini=True)
    idx=np.concatenate([rng.choice(i,len(i),replace=True) for i in q.groupby('year').indices.values()])
    loss=lambda v:np.mean((pred[v].to_numpy()[idx]-q.y.to_numpy()[idx])**2)
    return loss('Curve')-loss('Dual')
def run(s,p,d):
    ids=p.index[(p.survey==s)&(p.status=='train')]
    later=p[p.status=='later']
    test=d[d.parent.isin(later.index)].reset_index(drop=True)
    q=p.loc[test.parent].reset_index()
    assert not set(test.parent)&set(ids)
    q['view']=test.view;q['origin']=s
    # Only the curve model has features with dimensional units.
    conv=np.where(q.survey==s,1.,(3631.e6*10**(-.4*27.5))**(1 if s=='ATLAS' else -1))
    for c in test:
        if c.startswith('v_') and c.endswith(('peak_flux','beta','amplitude')):test[c]*=conv
    a,b,tags=cube(d,ids,test)
    y=p.loc[ids].family.to_numpy()
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=814)
    cv=Parallel(n_jobs=4)(delayed(fold_predict)(a,tags,y,it,iv) for it,iv in folds.split(ids,y))
    oof=pd.DataFrame(index=ids,columns=ARMS,dtype=float)
    for iv,res in cv:oof.iloc[iv]=res[ARMS].to_numpy()
    assert oof.notna().all().all()
    oof.assign(family=y).to_csv(OUT/f'oof_{s}.csv')
    ok=~test.view.str.startswith('loss')
    raw=forest(a,b,tags,y)
    raw.loc[~ok,['Curve','GBCurve']]=np.nan
    coeff=[]
    for arm in ARMS:
        cal=LogisticRegression(C=1,solver='lbfgs',tol=1e-9).fit(scorelog(oof[arm].to_numpy()),y=='Ibc')
        c0,c1=cal.intercept_[0],cal.coef_[0,0]
        coeff.append([arm,c0,c1])
        q[arm]=raw[arm]
        q[arm+'_cal']=expit(c0+c1*scorelog(raw[arm].to_numpy()).ravel())
    pd.DataFrame(coeff,columns=['arm','intercept','slope']).to_csv(OUT/f'calibrators_{s}.csv',index=False)
    q.to_parquet(TMP/f'pred_{s}.parquet',index=False)
    q[q.view=='base'].to_csv(OUT/f'pred_{s}.csv',index=False)
    print('scored',s,len(q),flush=True)
    ix=(q.survey==s)&(q.view=='base')
    results=Parallel(n_jobs=4,verbose=4)(delayed(draw_refit)(a,b[ix],tags,y,q[ix].reset_index(drop=True),seed) for seed in range(9801,10057))
    pd.DataFrame({'seed':range(9801,10057),'gain':results}).to_csv(OUT/f'refit_{s}.csv',index=False)
    print('refits',s,np.quantile(results,[.025,.5,.975]),flush=True)
if __name__=='__main__':
    p,d=get_inputs()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        for s in ('ATLAS','ZTF'):run(s,p,d)
