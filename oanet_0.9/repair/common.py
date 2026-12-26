from pathlib import Path
import numpy as np
import pandas as pd
from models import matrices,SEEDS,encode,ARM
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata
Q=Path('quantum/research_v2')
M=Path('models/research_v2')
E=Path('explain/research_v2')
V=Path('validation/v2')
for folder in (Q,M,E,V):folder.mkdir(exist_ok=True,parents=True)
cuts={2019:58484.,2020:58849.,2021:59215.}
def split(p,s,year,target=None):
    tr=p.index[(p.survey==s)&(p.status=='train')&(p.start+90<cuts[year])]
    val=p.index[(p.survey==(target or s))&((p.year==year) if year<2021 else (p.status=='later'))]
    assert not tr.intersection(val).size and p.loc[tr].start.max()+90<p.loc[val].start.min()
    return tr,val

def rank(a):
    return rankdata(-np.asarray(a),method='max',axis=-1)

def cv(idx,y,n=3):
    # Stratification on binary outcome avoids empty positive training folds.
    for i,j in StratifiedKFold(min(n,int(y.loc[idx].sum())),shuffle=True,random_state=814).split(idx,y.loc[idx]):
        yield idx[i],idx[j]

def forest(x,y,t,seed,leaf=3,trees=160):
    model=ExtraTreesClassifier(n_estimators=trees,min_samples_leaf=leaf,max_features='sqrt',
                              random_state=seed,n_jobs=1).fit(x,y)
    return model,model.predict_proba(t)[:,list(model.classes_).index('Ibc')]

def teacher(p,v,tr,val):
    assert tr.intersection(val).empty
    a=v[v.parent.isin(tr)]
    b=v[v.view=='base'].set_index('parent').loc[val]
    assert len(a)==len(tr)*5
    def fit(arm):
        cols=[k for k in a if k.startswith(ARM[arm])]
        x,t=encode(a[cols],b[cols])
        y=p.loc[a.parent,'family']
        return np.array(Parallel(n_jobs=4,prefer='threads')(delayed(train_one)(x,y,t,s) for s in SEEDS))
    def train_one(x,y,t,s):return forest(x,y,t,s,15)[1]
    return (fit('AugJoint')+fit('AugShape'))/2

def targets(p,v,tr,val):
    pred=teacher(p,v,tr,val)
    oof=pd.Series(index=tr,dtype=float)
    folds=pd.Series(index=tr,dtype=float)
    for i,(a,b) in enumerate(cv(tr,p.y)):
        oof.loc[b]=teacher(p,v,a,b).mean(0)
        folds.loc[b]=i
    assert oof.notna().all()
    return pd.DataFrame(dict(teacher=oof,fold=folds,role='train')), pd.DataFrame(dict(
        teacher=pred.mean(0),selected=rank(pred.mean(0))<=10,votes=(rank(pred)<=10).sum(0),role='validation'),index=val)

def save(df,file):
    df.to_csv(file,index=False,float_format='%.12g',lineterminator='\n')
