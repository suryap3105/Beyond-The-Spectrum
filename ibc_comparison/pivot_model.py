"""Training and batch inference for the physical light-curve experiment."""
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
from fit_bank import CACHE,features
from survey import CL
from physics import dl


def design(frame,known,arm='all'):
    # Never make missing-redshift indicators available to the photometry-only branch.
    free=frame.filter(regex='^free_').rename(columns=lambda k:k[5:])
    if known:
        p=frame.filter(regex='^known_').rename(columns=lambda k:k[6:]).copy()
        z=p.salt_z
        p['absolute']=frame.peakmag-np.array([25+5*np.log10(dl(v)/3.085677581491367e24) if v>0 else np.nan for v in z])
        p['free_zerr']=free.salt_z-z
        p['free_colour']=free.salt_colour
        p['free_ratio']=free.salt_arn_logratio
    else:
        p=free.copy()
    if arm=='dual':
        p=p[[k for k in p if 'cool' not in k and 'plateau' not in k]]
    if arm=='three':
        p=p[[k for k in p if 'cool' not in k]]
    if arm=='physics':
        return p
    obs=frame.filter(regex='^(shape_|peakmag|mag|obs_|aux_)').copy()
    if arm=='empirical':
        return obs
    return pd.concat([p,obs],axis=1)


def gbm(seed=19):
    return LGBMClassifier(n_estimators=135,num_leaves=8,learning_rate=.045,reg_lambda=1.4,
        min_child_samples=13,colsample_bytree=.57,n_jobs=1,verbosity=-1,force_col_wise=True,random_state=seed)


def probs(clf,x):
    # Native inference matches sklearn class order for the contiguous integer labels used here.
    p=clf.booster_.predict(x,num_threads=1)
    return np.c_[1-p,p] if p.ndim==1 else p


class Branch:
    def __init__(self,known,seeds=(19,41,73),arm='all'):
        self.known,self.seeds,self.arm=known,seeds,arm

    def matrix(self,d):
        x=design(d,self.known,self.arm)
        return x.reindex(columns=self.cols).to_numpy(float)

    def fill(self,x):
        return np.where(np.isfinite(x),x,self.center)

    def fit(self,d,y,b,weight=None):
        if self.known:
            assert d.known_salt_z.notna().all()
        y,b=np.asarray(y,int),np.asarray(b,bool)
        assert set(y)==set(range(y.max()+1)) and y.max() in (1,2)
        w=np.ones(len(d)) if weight is None else np.asarray(weight)
        design0=design(d,self.known,self.arm)
        self.cols=sorted(design0.columns[design0.notna().any()])
        x=design0[self.cols].to_numpy(float)
        self.center=np.nanmedian(x,axis=0)
        self.classes=y.max()+1
        self.prior=np.bincount(y,weights=w)/w.sum()
        self.boost=[]
        for seed in self.seeds:
            flat=gbm(seed).fit(x,y,sample_weight=w)
            heads=[]
            if self.classes==3:
                for neg in [0,1]:
                    sel=(y==neg)|(y==2)
                    heads.append(gbm(seed).fit(x[sel],(y[sel]==2).astype(int),sample_weight=w[sel]))
            self.boost.append((flat,heads))
        self.et=ExtraTreesClassifier(n_estimators=320,min_samples_leaf=2,max_features='sqrt',
                    random_state=19,n_jobs=1).fit(self.fill(x),y,sample_weight=w)
        self.guard=None
        if b.any() and self.classes==3:
            assert np.all(y[b]==1)
            keep=b|(y==2)
            # Only comparisons among stripped-envelope candidates. Never use evaluation subtypes.
            self.guard=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,random_state=73,
                max_features=.24,n_jobs=1).fit(self.fill(x[keep]),b[keep].astype(int),sample_weight=w[keep])
            self.rate=np.average(b[keep],weights=w[keep])
        return self

    def predict(self,d):
        x=self.matrix(d)
        flat,pair=[],[]
        for clf,heads in self.boost:
            f=probs(clf,x)
            flat.append(f)
            if heads:
                odds=[np.exp(-np.clip(h.booster_.predict(x,raw_score=True,num_threads=1),-30,30)) for h in heads]
                a=np.column_stack([*odds,np.ones(len(x))])
                pair.append(a/a.sum(1,keepdims=True))
            else:
                pair.append(f)
        flat,pair=np.mean(flat,axis=0),np.mean(pair,axis=0)
        et=self.et.predict_proba(self.fill(x))
        blend=(flat+pair+et)/3
        guarded=blend.copy()
        if self.guard is not None:
            q=self.guard.predict_proba(self.fill(x))[:,1]
            # Only discount above-training-baseline IIb risk. Move the mass to Type II.
            loss=blend[:,2]*np.clip((q-self.rate)/(1-self.rate),0,1)
            guarded[:,2]-=loss
            guarded[:,1]+=loss
        return dict(flat=flat,pair=pair,et=et,blend=blend,guard=guarded)


def train(train_data,labels,use_z,seeds=(19,41,73),arm='all'):
    d=pd.concat(train_data)
    ok=d.known_salt_z.notna() if use_z else np.ones(len(d),bool)
    d=d[ok]
    l=labels.loc[d.index]
    # Parent weights sum equally even after adding perturbed views.
    w=1./d.groupby(level=0).peakmag.transform('size').values
    return Branch(use_z,seeds,arm).fit(d,l.family.map(CL.index),l.label.eq('SN IIb'),w)


def route(models,frame):
    mask=frame.get('known_salt_z',pd.Series(np.nan,index=frame.index)).notna().to_numpy()
    out={}
    for idx,keep in [(0,~mask),(1,mask)]:
        if keep.any():
            for name,x in models[idx].predict(frame[keep]).items():
                if name not in out:
                    out[name]=np.zeros((len(frame),3))
                out[name][keep]=x
    return out


def validate(x,day):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=4 or not len(x) or not np.isfinite(x[:,0]).all():
        raise ValueError('Expected at least one timed detection with four fields')
    x=x[np.argsort(x[:,0],kind='stable')]
    x=x[x[:,0]<=x[0,0]+day]
    if np.any(x[:,2]<5*x[:,3]):
        raise ValueError('Use positive episode detections with S/N at least five')
    return x


class PhysicalClassifier:
    """Load only checkpoints generated locally by run_pivot.py."""
    def __init__(self,survey='ZTF',day=30):
        if survey not in ('ATLAS','ZTF') or day not in (14,30,60,90):
            raise ValueError('Invalid survey or cutoff')
        self.survey,self.day=survey,day
        self.models=joblib.load(CACHE/f'{survey}_{day}.joblib')

    def predict(self,visits,info,arm='guard',no_z=False):
        if not visits or set(info.index)!=set(visits) or not info.index.is_unique:
            raise ValueError('Provide a unique metadata row for each event')
        d=[]
        for k,v in visits.items():
            r=info.loc[k]
            z=np.nan if no_z or pd.isna(r.get('z')) else float(r.z)
            d.append(features(validate(v,self.day),self.survey,[r.ext0,r.ext1],z,
                              27.5 if self.survey=='ZTF' else 23.9))
        frame=pd.DataFrame(d,index=list(visits))
        with threadpool_limits(limits=1):
            a=route(self.models,frame)[arm]
        return pd.DataFrame(a,index=list(visits),columns=CL)
