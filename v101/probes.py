"""Comparable probability probes, fold assignment, and label-free transport from 2025."""
from base import *
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMClassifier
from scipy.special import softmax

def transport(h,old,proxy,outfile):
    cols=["redshift","peak_mag","peak_snr","night_count","gr_balance","pre_span","post_span","cadence","prior_support"]
    ids=np.r_[old,proxy]
    a=h.iloc[ids][cols].to_numpy(float)
    for j in (2,3,5,6,7):a[:,j]=np.log1p(np.clip(a[:,j],0,None))
    origin=np.r_[np.zeros(len(old),int),np.ones(len(proxy),int)]
    p=np.zeros(len(ids))
    for k,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(a,origin)):
        m=HistGradientBoostingClassifier(max_iter=70,learning_rate=.07,max_leaf_nodes=9,l2_regularization=5,random_state=SEED+k)
        m.fit(a[tr],origin[tr])
        p[va]=m.predict_proba(a[va])[:,1]
    auc=roc_auc_score(origin,p)
    raw=(p/(1-p)*len(old)/len(proxy))[:len(old)]
    weight=np.clip(raw,.2,5.)
    ess=weight.sum()**2/(weight@weight)
    pd.DataFrame(dict(object_id=h.index[old],propensity=p[:len(old)],ratio=raw,weight=weight)).to_csv(R/("weights_"+outfile+".csv"),index=False)
    stats=[]
    for j,c in enumerate(cols):
        src,tgt=a[:len(old),j],a[len(old):,j]
        use=np.isfinite(src)
        den=np.sqrt((np.nanvar(src)+np.nanvar(tgt))/2)
        f=lambda m:(m-np.nanmean(tgt))/den if den else np.nan
        stats.append(dict(pool=outfile,field=c,smd=f(np.nanmean(src)),weighted_smd=f(np.average(src[use],weights=weight[use])),
                        domain_auc=auc,n=len(old),effective_n=ess,clipped=np.mean(weight!=raw)))
    pd.DataFrame(stats).to_csv(R/("balance_"+outfile+".csv"),index=False)
    answer=np.ones(len(h))
    answer[old]=weight
    return answer

def matrix(x,names):
    return np.ascontiguousarray(np.column_stack([x[k] for k in names.split("+")]),dtype="f4")

def model(kind,seed):
    if kind=="lgb":
        return LGBMClassifier(n_estimators=100,learning_rate=.055,num_leaves=13,max_depth=5,
            min_child_samples=17,reg_lambda=2.,max_bin=95,force_col_wise=True,
            verbosity=-1,random_state=seed,n_jobs=1)
    if kind=="extra":
        return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
             ExtraTreesClassifier(n_estimators=150,min_samples_leaf=4,max_features="sqrt",random_state=seed,n_jobs=1))
    raise ValueError(kind)

def fit(a,y,idx,ref,kind,seed,importance=None,natural=False):
    m=model(kind,seed)
    w0=np.ones(len(idx)) if importance is None else importance[idx]
    ct=np.bincount(y[ref],minlength=3).astype(float)
    if natural:ct=np.bincount(y[idx],minlength=3).astype(float)
    assert ct.min()>0
    mass=np.sqrt(ct)
    weights=w0*(mass/np.bincount(y[idx],weights=w0,minlength=3))[y[idx]]
    weights/=weights.mean()
    assert np.allclose(np.bincount(y[idx],weights=weights)/len(idx),mass/mass.sum())
    extra={"sample_weight" if kind=="lgb" else "extratreesclassifier__sample_weight":weights}
    m.fit(a[idx],y[idx],**extra)
    return m

def folds(y,idx,old,flavor,seed=SEED):
    # Identical folds for existing parents across additions and information arms.
    out=np.full(len(y),-1)
    for k in np.unique(flavor[idx]):
        u=idx[flavor[idx]==k]
        rng=np.random.default_rng(seed+int(k))
        for c in range(3):
            for flag in (0,1):
                v=rng.permutation(u[(y[u]==c)&(old[u]==flag)])
                out[v]=np.arange(len(v))%5
    assert (out[idx]>=0).all()
    return out

def train(a,y,idx,ref,fold,kind,seed=SEED,importance=None,natural=False):
    oof=np.full((len(y),3),np.nan)
    for k in range(5):
        tr=idx[fold[idx]!=k]
        keep=ref[fold[ref]!=k]
        held=idx[fold[idx]==k]
        if not len(held):continue
        m=fit(a,y,tr,keep,kind,seed+k,importance,natural)
        oof[held]=m.predict_proba(a[held])
    assert np.isfinite(oof[idx]).all()
    ca=idx[fold[idx]<2]
    th=idx[fold[idx]>=2]
    temp=temperature(y[ca],oof[ca])
    prob=calibrated(oof[idx],temp)
    cut=cutoff(y[th],calibrated(oof[th],temp)[:,2])
    m=fit(a,y,idx,ref,kind,seed+5,importance,natural)
    return m,temp,cut,prob
