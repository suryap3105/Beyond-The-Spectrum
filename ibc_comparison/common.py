"""Offline exploratory comparisons. Run with the OANet 0.9 interpreter."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve, roc_auc_score, log_loss

OUT = Path(__file__).resolve().parent
OA = OUT.parent / 'oanet_0.9'
sys.path.insert(0, str(OA))
from models import encode, SEEDS, fit_arm


def stats(y, years, p):
    y, years, p = map(np.asarray, (y, years, p))
    assert len(y) == len(years) == len(p) and np.isfinite(p).all()
    assert min(p) >= 0 and max(p) <= 1
    ranked = pd.Series(p).groupby(years).rank(method='max', ascending=False)
    top = ranked.to_numpy() <= 10
    fp, tp, _ = roc_curve(y, p, drop_intermediate=False)
    pred = p > .5
    hit = y @ pred
    return dict(N=len(y), positives=y.sum(), AP=average_precision_score(y,p),
                Brier=np.mean((y-p)**2), logloss=log_loss(y, p), AUC=roc_auc_score(y,p),
                R02=tp[fp<=.02].max(), hits=y@top, reviews=top.sum(),
                accuracy=np.mean(pred==y), TP=hit, FP=pred.sum()-hit,
                precision=hit/pred.sum() if pred.sum() else np.nan,
                recall=hit/y.sum(), F1=2*hit/(pred.sum()+y.sum()), mean_score=p.mean())


def paired(y, years, ref, pred, draws=4000):
    """Within-year paired resampling of fixed scores. Boundary ties excluded as a block."""
    y, years, ref, pred = map(np.asarray, (y,years,ref,pred))
    rng = np.random.default_rng(901)
    blocks = [np.where(years==k)[0] for k in np.unique(years)]
    def score(rows, p):
        o = np.argsort(-p, kind='stable')
        e = np.r_[p[o][:-1] != p[o][1:], True]
        n = np.cumsum(rows[o])[e]
        h = np.cumsum(rows[o]*y[o])[e]
        ap = (np.diff(h,prepend=0)*h/np.maximum(n,1)).sum()/max(h[-1],1)
        hits = 0
        for b in blocks:
            k=b[np.argsort(-p[b],kind='stable')]
            last=np.r_[p[k][:-1]!=p[k][1:],True]
            hits += np.cumsum(rows[k]*y[k])[last & (np.cumsum(rows[k])<=10)].max(initial=0)
        hard=(p>.5)
        t = (rows*y*hard).sum()
        return np.array([ap,-np.mean(rows*(y-p)**2),hits,
                         2*t/max((rows*(hard+y)).sum(),1), np.mean(rows*(hard==y))])
    def diff(w):
        return score(w,pred)-score(w,ref)
    delta=diff(np.ones(len(y),int))
    for k,a,b in zip(['AP','Brier','hits','F1','accuracy'],delta,[1,-1,1,1,1]):
        assert np.isclose(a,b*(stats(y,years,pred)[k]-stats(y,years,ref)[k]))
    samples=[]
    for _ in range(draws):
        rows=np.bincount(np.concatenate([rng.choice(b,len(b)) for b in blocks]),minlength=len(y))
        samples.append(diff(rows))
    lo,hi=np.quantile(samples,[.025,.975],axis=0)
    return pd.DataFrame(dict(metric=['AP','Brier_reduction','hits','F1','accuracy'],delta=delta,lo=lo,hi=hi))
