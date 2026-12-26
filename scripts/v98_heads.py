"""Parent-level probability integration, constrained hierarchy and train-only hard-negative ranking."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path("runs/v98-numerics").resolve()))
from lightgbm import LGBMClassifier
from scipy.special import expit, logit, softmax
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from v98_protocol import SEED


def tree(published=False):
    cfg=dict(n_estimators=100,num_leaves=13,max_depth=5,min_child_samples=17,learning_rate=.055,reg_lambda=2.)
    if published:
        cfg=dict(n_estimators=250,num_leaves=20,max_depth=5,reg_alpha=5.,boosting_type="dart",data_sample_strategy="goss")
    return LGBMClassifier(**cfg,verbosity=-1,random_state=SEED,n_jobs=1)


def fitrows(a,y,mode):
    rng=np.random.default_rng(SEED)
    counts=np.bincount(y)
    if mode in ("sp_balanced","sp_published","phase_sp","fusion_sp"):
        numbers=np.maximum(1,np.rint(5*counts.max()/counts).astype(int))[y]
    elif mode=="sp_natural":
        numbers=np.full(len(a),5)
    elif mode in ("propagate","hierarchy","minority","rank","expanded","fusion"):
        numbers=np.full(len(a),4)
    else:
        return a[:,0],y
    parents=np.repeat(np.arange(len(a)),numbers)
    # Draw zero is a point estimate for the empirical physics arm.
    draw=rng.integers(1 if a.shape[1]>1 else 0,a.shape[1],size=len(parents))
    return a[parents,draw],y[parents]


class Head:
    def fit(self,a,y,mode,classes,matching=None):
        self.classes=list(classes);self.mode=mode
        self.prior=np.bincount(y,minlength=len(classes))/len(y)
        X,target=fitrows(a,y,mode)
        self.hier=mode in ("hierarchy","minority","rank","expanded","fusion")
        self.integrate=self.hier or mode in ("propagate","sp_natural","sp_balanced","sp_published","phase_sp","fusion_sp")
        if not self.hier:
            estimator=tree(mode in ("sp_published","phase_sp","fusion_sp"))
            if mode in ("sp_natural","sp_balanced","sp_published","fusion_sp"):
                estimator.set_params(n_jobs=3)
            self.flat=estimator.fit(X,target)
            return self
        cc=target!=0
        self.q=tree().fit(X,cc)
        inner=target[cc]==2
        self.weight=(np.sum(~inner)/max(1,np.sum(inner)))**.5 if mode!="hierarchy" else 1.
        self.r=tree().fit(X[cc],inner,sample_weight=np.where(inner,self.weight,1.))
        if mode=="rank":
            self.fit_rank(a[:,0],y,matching)
        return self

    def fit_rank(self,x,y,matching):
        score=np.empty(len(x))
        splitter=StratifiedKFold(3,shuffle=True,random_state=SEED)
        for train,val in splitter.split(x,y):
            base=tree().fit(x[train],y[train])
            score[val]=base.predict_proba(x[val])[:,2]
        self.scaler=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),RobustScaler())
        scaled=np.clip(self.scaler.fit_transform(x),-8,8)
        nuisance=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),RobustScaler()).fit_transform(matching)
        positives=np.flatnonzero(y==2)
        differences=[];pairs=[]
        for i in positives:
            for family in (0,1):
                neg=np.flatnonzero(y==family)
                hard=neg[score[neg]>=np.quantile(score[neg],.65)]
                distance=np.square((nuisance[hard]-nuisance[i]).clip(-8,8)).sum(1)
                chosen=hard[np.argsort(distance,kind="stable")[:3]]
                differences.extend(scaled[i]-scaled[chosen]);pairs.extend((int(i),int(j)) for j in chosen)
        dx=np.asarray(differences)
        self.rank_model=LogisticRegression(C=.04,fit_intercept=False,max_iter=400).fit(np.vstack([dx,-dx]),np.repeat([1,0],len(dx)))
        raw=self.rank_model.decision_function(scaled)
        self.rank_center=float(np.median(raw))
        self.rank_scale=max(float(np.std(raw)),1e-6)
        self.pairs=pairs

    def predict(self,a):
        if not self.integrate:a=a[:,:1]
        elif self.mode in ("sp_natural","sp_balanced","sp_published"):a=a[:,1:]
        X=a.reshape(-1,a.shape[-1])
        if not self.hier:
            pred=self.flat.predict_proba(X)
        else:
            q=self.q.predict_proba(X)[:,1]
            r=self.r.predict_proba(X)[:,1]
            odds=logit(np.clip(r,1e-9,1.-1e-9))-np.log(self.weight)
            if self.mode=="rank":
                scaled=np.clip(self.scaler.transform(X),-8,8)
                rank=(self.rank_model.decision_function(scaled)-self.rank_center)/self.rank_scale
                odds+=.35*rank.clip(-4,4)
            r=expit(odds)
            pred=np.column_stack([1-q,q*(1-r),q*r])
        p=pred.reshape(len(a),a.shape[1],-1).mean(axis=1)
        unsupported=~np.isfinite(a).any(axis=(1,2))
        p[unsupported]=self.prior
        return p,~unsupported


def calibrate(p,y):
    logp=np.log(p.clip(1e-12))
    def loss(t):
        q=softmax(logp/t,axis=1)
        return -np.log(q[np.arange(len(y)),y].clip(1e-12)).mean()
    return float(minimize_scalar(loss,bounds=(.4,5.),method="bounded").x)


def apply_calibration(p,temp):return softmax(np.log(p.clip(1e-12))/temp,axis=1)


def evidence_score(p,prior,index):
    adjusted=p/np.asarray(prior).clip(1e-12)
    return adjusted[:,index]/adjusted.sum(1)
