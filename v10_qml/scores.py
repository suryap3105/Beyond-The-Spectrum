"""Event-weighted metrics and paired uncertainty conditional on fitted models."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from fit import PLAN


def ranking(y, s):
    ok = np.isfinite(s)
    t, v = y[ok] == 2, s[ok]
    order = np.argsort(-v, kind='stable')
    end = np.r_[np.diff(v[order]) != 0, True]
    tp = np.cumsum(t[order])[end]
    fp = np.cumsum(~t[order])[end]
    return dict(AP=average_precision_score(t, v), AUC=roc_auc_score(t, v),
                low=max(tp[fp*50 <= (~t).sum()], default=0)/t.sum(),
                tp32=max(tp[fp <= 32], default=0),
                need50=min(fp[tp >= 50], default=np.nan))


def evaluate(y, v, column=3):
    p, d = v[:, :3], v[:, column]
    ok, target, alert = d >= 0, y == 2, d == 2
    assert np.isfinite(p[ok]).all() and np.isnan(p[~ok]).all()
    np.testing.assert_allclose(p[ok].sum(1), 1., atol=1e-8)
    tp, fp = sum(alert & target), sum(alert & ~target)
    r, f = tp/target.sum(), fp/(~target).sum()
    pp = .083*r/(.083*r+.917*f) if tp+fp else np.nan
    loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    means = [loss[(y == j) & ok].mean() for j in range(3)]
    f1 = [2*sum((y == j) & (d == j))/(sum(y == j)+sum(d == j)) for j in range(3)]
    def pair(j):
        m = ok & (target | (y == j))
        if (y[m] == j).sum() == 0 or not target[m].any():
            return np.nan
        return roc_auc_score(target[m], p[m, 2]/(p[m, 2]+p[m, j]))
    q = p[ok, 2]
    stats = ranking(y, p[:, 2])
    # The fixed 32/50 counts are meaningful for sparse evaluation only.
    if len(y) != 1493:
        stats.pop('tp32')
        stats.pop('need50')
    gates = [r >= .6, pp >= .7, f <= .04, stats['AP'] >= .65, stats['low'] >= .6,
             np.mean(f1) >= .8, loss[ok].mean() <= .6, np.mean(means) <= .65]
    return dict(n=len(y), scored=ok.sum(), ibc=target.sum(), tp=tp, fp=fp,
                precision=tp/(tp+fp) if tp+fp else np.nan, precision083=pp,
                recall=r, FPR=f, **stats, macro_f1=np.mean(f1), recall_II=np.mean(d[y == 1] == 1),
                loss=loss[ok].mean(), balanced=np.mean(means), loss_ibc=means[2],
                brier=np.mean((q-target[ok])**2),
                ECE=np.abs(np.bincount(np.minimum((q*10).astype(int), 9),
                                       weights=q-target[ok])).sum()/len(q),
                pred_ibc=q.mean(), actual_ibc=target[ok].mean(), vs_Ia=pair(0), vs_II=pair(1),
                gates=sum(gates), passed=ok.all() and all(gates))


def boot(y, main, methods):
    # Unit of resampling is the physical parent. Same random counts across models.
    rng = np.random.default_rng(PLAN['seed'])
    reps = 2000
    weights = np.ones((reps+1, len(y)), dtype=np.int16)
    for c in range(3):
        ids = np.flatnonzero(y == c)
        weights[1:, ids] = rng.multinomial(len(ids), np.ones(len(ids))/len(ids), reps)
    cache = {}
    for name in methods:
        p = main[name][:, 2]
        j = np.flatnonzero(np.isfinite(p))
        j = j[np.argsort(-p[j], kind='stable')]
        last = np.r_[np.diff(p[j]) != 0, True]
        t = y[j] == 2
        parts = []
        for batch in np.array_split(weights, 24):
            w = batch[:, j]
            n = np.cumsum(w, axis=1, dtype=np.int32)[:, last]
            a = np.cumsum(w*t, axis=1, dtype=np.int32)[:, last]
            b = n-a
            prec = a/np.maximum(n, 1)
            ap = (np.diff(a, axis=1, prepend=0)*prec).sum(1)/a[:, -1]
            low = np.where(b*50 <= b[:, -1:], a, 0).max(1)/a[:, -1]
            brier = (w @ ((p[j]-t)**2))/n[:, -1]
            parts.append(np.c_[ap, low, brier])
        cache[name] = np.vstack(parts)
        std = evaluate(y, main[name])
        np.testing.assert_allclose(cache[name][0], [std['AP'], std['low'], std['brier']])
    rows = []
    for challenger in methods:
        for base in ['H', 'calibration', 'rbf', 'product', 'compact']:
            if challenger == base:
                continue
            for metric, values in zip(['AP', 'low', 'brier'], (cache[challenger]-cache[base]).T):
                ll, lo, hi, hh = np.quantile(values[1:], [.005, .025, .975, .995])
                rows.append(dict(model=challenger, base=base, metric=metric, delta=values[0],
                                 lo95=lo, hi95=hi, lo99=ll, hi99=hh))
    return rows
