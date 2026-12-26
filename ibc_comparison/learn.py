"""Small-sample Ibc estimators. All feature selection and probability fits are local to training."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from scipy.special import logit, expit
from sklearn.metrics import precision_recall_curve


def boost(seed=19):
    return LGBMClassifier(n_estimators=100, num_leaves=9, learning_rate=.055,
                          min_child_samples=15, reg_lambda=1., colsample_bytree=.7,
                          n_jobs=1, random_state=seed, verbosity=-1, force_col_wise=True)


def trees(x, y, t, leaf=3, count=320, seed=19):
    # Fit imputation and indicators on training only
    mask = np.isfinite(x).any(axis=0)
    x, t = x[:, mask], t[:, mask]
    center = np.nanmedian(x, axis=0)
    miss = np.isnan(x).any(axis=0)
    def clean(m):
        return np.c_[np.where(np.isnan(m),center,m),np.isnan(m[:,miss])]
    clf = ExtraTreesClassifier(n_estimators=count,min_samples_leaf=leaf,
                               max_features='sqrt',n_jobs=1,random_state=seed)
    return clf.fit(clean(x),y).predict_proba(clean(t))


def comparisons(x,y,t):
    """Labels 0 Ia, 1 II, 2 Ibc. Pairwise odds are relative to the same Ibc class."""
    assert set(y)=={0,1,2}
    flat = boost().fit(x,y).predict_proba(t)
    odds = []
    for neg in (0,1):
        k = (y==neg)|(y==2)
        score = boost().fit(x[k],y[k]==2).predict(t,raw_score=True)
        odds.append(np.exp(-np.clip(score,-30,30)))
    pair = np.column_stack([*odds,np.ones(len(t))])
    pair /= pair.sum(axis=1,keepdims=True)
    et = trees(x,y,t)
    return dict(ET=et, GBM=flat, pair=pair, blend=(flat+pair+et)/3)


def calibrate(p,y,test):
    def feature(v):
        return logit(np.clip(v,1e-4,1-1e-4)).reshape(-1,1)
    m = LogisticRegression(C=1.).fit(feature(p),y)
    return m.predict_proba(feature(p))[:,1],m.predict_proba(feature(test))[:,1]


def cutoff(y,p):
    prec,rec,thr=precision_recall_curve(y,p)
    f=2*prec*rec/np.maximum(prec+rec,1.e-12)
    return thr[np.argmax(f[:-1])]
