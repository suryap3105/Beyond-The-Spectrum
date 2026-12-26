"""Parent-weighted flat classifiers, explicit physical fallback, and two optional boundary heads."""
from dataclasses import dataclass,replace
import numpy as np
from scipy.special import logit
from v98_heads import tree,Head
from v99_censored import IntervalDensity
from v99_fusion import features
from v99_temporal_split import matched_extras
from v99_reconcile import reconcile
from v99_protocol import CL,SEED

@dataclass(frozen=True)
class Recipe:
    base:str="F0"
    gamma:float=.5
    prior:bool=False
    expanded:bool=False
    phase:bool=False
    union:str=""
    ia:bool=False
    ii:bool=False
    regime:str="full"
    def key(self):
        return "_".join(map(str,(self.base,self.gamma,int(self.prior),int(self.expanded),int(self.phase),self.union or "det",int(self.ia),int(self.ii),self.regime)))

def weights(y,gamma,samples=1):
    freq=np.bincount(y,minlength=3).clip(1)
    a=freq[y].astype(float)**(-gamma);a/=a.mean()
    return np.repeat(a/samples,samples)

def learner():
    return tree().set_params(n_estimators=90,min_child_samples=15,n_jobs=2,max_bin=95,verbosity=-1)

class Data:
    def __init__(self,h,bank,post,meta):
        self.h=h;self.bank=bank;self.post=post;self.meta=meta;self.cache={}
    def representation(self,regime):
        if regime not in self.cache:self.cache[regime]=features(self.bank,self.post,self.meta,self.h,regime)
        return self.cache[regime]
    def support(self,idx):
        h=self.h.iloc[idx]
        return h.Q_D.to_numpy(bool),h.Q_U.to_numpy(bool),h.forced.to_numpy()>0,np.isfinite(self.post[idx,0,0])
    def make(self,rec,idx,route,density=None):
        f=self.representation(rec.regime);b=self.bank
        if route=="union":
            x=b["C"][idx,0];key=rec.union
        elif route=="physical":
            x=f["a"][idx,0];key="D"
        else:
            key="D"
            if rec.base=="legacy":x=b["L"][idx]
            elif rec.base=="C":x=b["C"][idx,0]
            elif rec.base in ("F0","F4"):
                # F0 exactly preserves the historical independent-index convention.
                count=12 if rec.base=="F0" else 128
                s=f["sp"][idx]
                if rec.base=="F0":
                    s=np.concatenate([np.median(s,axis=1,keepdims=True),s[:,:11]],axis=1)
                    phys=f["a"][idx]
                else:phys=np.repeat(np.median(f["a"][idx],axis=1)[:,None,:],count,axis=1)
                extra=np.repeat(np.column_stack([f["z"][idx],f["mag"][idx]])[:,None,:],count,axis=1)
                x=np.concatenate([phys,s,extra],axis=2)
            else:x=f[rec.base][idx]
        if rec.phase or route=="union":
            more=np.column_stack([b[key][idx],density.features(b[key+"B"][idx])])
            if x.ndim==3:more=np.repeat(more[:,None,:],x.shape[1],axis=1)
            x=np.concatenate([x,more],axis=-1)
        return x.astype("f4",copy=False)

class Flat:
    def fit(self,D,idx,recipe,route):
        self.recipe=recipe;self.route=route;self.density=None
        y=D.h.iloc[idx].truth.map(CL.index).to_numpy()
        key=recipe.union if route=="union" else "D"
        if recipe.phase or route=="union":self.density=IntervalDensity().fit(D.bank[key+"B"][idx],y)
        x=D.make(recipe,idx,route,self.density);gamma=recipe.gamma if recipe.base.startswith("F") else 0.
        self.boundaries={}
        if route=="main" and recipe.base=="F0":
            self.model=Head().fit(x,y,"fusion_sp",CL)
            self.prior=np.bincount(y)*np.maximum(1,np.rint(5*np.bincount(y).max()/np.bincount(y)))
            self.prior=self.prior/self.prior.sum()
        else:
            n=x.shape[1] if x.ndim==3 else 1
            w=weights(y,gamma,n);rows=x.reshape(-1,x.shape[-1]);labels=np.repeat(y,n)
            estimator=tree() if route=="main" and recipe.base in ("legacy","C") and not recipe.phase else learner()
            self.model=estimator.fit(rows,labels,sample_weight=w)
            self.prior=np.bincount(labels,weights=w,minlength=3)/w.sum()
        if recipe.ia or recipe.ii:
            central=x[:,0] if x.ndim==3 else x
            for c,active in enumerate([recipe.ia,recipe.ii]):
                if active:
                    m=(y==2)|(y==c)
                    self.boundaries[c]=learner().fit(central[m],y[m]==2)
        return self
    def predict(self,D,idx):
        x=D.make(self.recipe,idx,self.route,self.density)
        if isinstance(self.model,Head):p=self.model.predict(x)[0]
        elif x.ndim==3:p=self.model.predict_proba(x.reshape(-1,x.shape[-1])).reshape(len(x),x.shape[1],3).mean(1)
        else:p=self.model.predict_proba(x)
        if self.boundaries:
            odds=np.zeros((len(p),2));w=np.zeros(2);central=x[:,0] if x.ndim==3 else x
            for c,model in self.boundaries.items():odds[:,c]=logit(model.predict_proba(central)[:,1].clip(1e-8,1-1e-8));w[c]=.5
            p=reconcile(p,odds,w)
        return p

class Routed:
    def fit(self,D,block,recipe):
        self.recipe=recipe;self.models={};train=block["train"].copy()
        self.matches=[]
        if recipe.expanded:
            extra,self.matches=matched_extras(D.h,block,bool(recipe.union));train=np.r_[train,extra]
        if recipe.union:
            # Include genuinely historical union-only development parents on the training side.
            h=D.h
            extra=np.flatnonzero((h["sample"].eq("development")&h.truth.isin(CL)&~h.Q_D&h.Q_U&h.redshift.gt(0)&h.available_mjd.le(block["train_end"])).to_numpy())
            train=np.unique(np.r_[train,extra])
        self.train=train;qd,qu,forced,sp=D.support(train)
        main=qd & (sp if recipe.base.startswith("F") else True)
        y=D.h.iloc[train].truth
        self.pop=y.value_counts(normalize=True).reindex(CL).to_numpy()
        self.models["main"]=Flat().fit(D,train[main],recipe,"main")
        if recipe.base.startswith("F"):self.models["physical"]=Flat().fit(D,train[qd],recipe,"physical")
        supported=qu&forced
        self.union_only_ready=False
        if recipe.union and supported.sum()>=10 and set(y[supported])==set(CL):
            self.models["union"]=Flat().fit(D,train[supported],recipe,"union")
            self.union_only_ready=set(y[supported&~qd])>=set(["Ibc"]) and y[supported&~qd].nunique()>=2
        return self
    def predict(self,D,idx):
        qd,qu,forced,sp=D.support(idx)
        routes=np.full(len(idx),"abstain",dtype=object);routes[qd]="main"
        if "physical" in self.models:routes[qd&~sp]="physical"
        if "union" in self.models:routes[qu&forced&(qd|self.union_only_ready)]="union"
        if self.recipe.regime != "none":
            z=D.h.iloc[idx].redshift.to_numpy(float)
            routes[~np.isfinite(z) | (z<=0)]="abstain"
        p=np.tile(self.pop,(len(idx),1));eff=p.copy()
        for name,model in self.models.items():
            select=routes==name
            if select.any():
                p[select]=model.predict(D,idx[select]);eff[select]=model.prior
        return p,eff,routes
