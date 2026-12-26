"""Paired chronological parent resampling and tie-aware low-FPR statistics."""
import numpy as np
import pandas as pd

from v991_common import CL, measures
from v991_fit import subtype_mask


def ordered(t):
    if t.parent.duplicated().any() or t.object_id.duplicated().any():
        raise ValueError("Expected one forecast per physical parent")
    return t.sort_values(["fold","parent"]).reset_index(drop=True)


def matched(left, right):
    cols = ["fold","object_id","parent","truth","subtype"]
    if not left[cols].equals(right[cols]):
        raise ValueError("Unmatched physical parents, labels or chronological roles")


def draws(t, n=500):
    rng = np.random.default_rng(99108)
    w = np.zeros((n+1, len(t)), dtype=np.uint16)
    for ix in t.groupby(["fold","truth"], sort=True).indices.values():
        w[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), n)
    w[0] = 1
    return w


def ranks(pos, scores, w):
    order = np.argsort(-scores, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(scores[order])), len(pos)-1]
    tp = np.cumsum(w[:, order] * pos[order], axis=1)[:, end]
    fp = np.cumsum(w[:, order] * ~pos[order], axis=1)[:, end]
    tpr = tp / tp[:, -1:]
    fpr = fp / fp[:, -1:]
    dy = np.diff(tpr, axis=1, prepend=0.)
    dx = np.diff(fpr, axis=1, prepend=0.)
    width = np.minimum(dx, (.02 - (fpr-dx)).clip(0))
    fraction = np.divide(width, dx, out=np.zeros_like(dx), where=dx>0)
    area = (width * (tpr-dy + .5*dy*fraction)).sum(1) / .02
    ap = (dy * tp / np.maximum(1, tp+fp)).sum(1)
    return ap, area, np.where(fpr <= .02, tpr, 0.).max(axis=1)


def statistics(t, w):
    y = t.truth.map(CL.index).to_numpy()
    p = t[CL].to_numpy()
    decision = t.decision.map({**dict(zip(CL, range(3))), "abstain": -1}).to_numpy()
    pos = y == 2
    ap, area, low = ranks(pos, p[:, 2], w)
    out = dict(AP=ap, pAUC02=area, low=low)
    loss = -np.log(p[np.arange(len(y)), y].clip(1e-15))
    out["log_loss"] = (w @ loss) / w.sum(1)
    out["balanced_loss"] = sum(w[:, y==k] @ loss[y==k] / w[:, y==k].sum(1) for k in range(3))/3
    for k, name in enumerate(CL[:2]):
        use = (y == k) | pos
        score = p[use, 2] / (p[use, 2] + p[use, k]).clip(1e-12)
        out[name+"_boundary_AP"] = ranks(pos[use], score, w[:, use])[0]
        out[name+"_recall"] = (w[:, y==k] @ (decision[y==k] == k)) / w[:, y==k].sum(1)
    for group in ("D1","D2","D3","D4"):
        mask = subtype_mask(t, group).to_numpy()
        denominator = w[:, mask].sum(1)
        numerator = w[:, mask] @ (decision[mask] == 2)
        out[group] = np.divide(numerator, denominator, out=np.full(len(w), np.nan), where=denominator>0)
    return pd.DataFrame(out)


def differences(left, right):
    left, right = ordered(left), ordered(right)
    matched(left, right)
    w = draws(left)
    a, b = statistics(left, w), statistics(right, w)
    for t, values in ((left,a), (right,b)):
        actual = measures(t)
        if not all(np.isclose(actual[k], values[k].iloc[0]) for k in ("AP","pAUC02","low","log_loss","balanced_loss")):
            raise ValueError("Bootstrap estimator differs from point estimator")
    diff = a - b
    result = {}
    for k in diff:
        result["delta_"+k] = diff[k].iloc[0]
        result[k+"_lo"], result[k+"_hi"] = diff[k].iloc[1:].quantile([.025,.975])
    return result
