"""Read-only upstream inputs. This fitting module never reads the 69/45 error tags."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from models import METHODS, encode, heads, calibrate, check_circuit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = json.loads((HERE / 'protocol.json').read_text())
ARMS = ['H'] + PLAN['stress']
NAMES = ('H', 'calibration', *METHODS, 'sed')
INPUTS = ['v101s/results/joint_parents.csv', 'v101_102e/results/repair_oof.npz',
          'v103j/features.csv', 'v103j/pred.npz', 'v101_102j/visits.csv',
          'v101_102j/frozen.npz', 'v101_102k/visits.csv', 'v101_102k/pred.npz',
          'v101_102k/hosts.csv', 'v101_102k/follow.npz', 'v101_102l/calibrated_events.csv',
          'v101_102l/inference186.npz', 'v101_102l/inference812.npz',
          'v101_102l/replay.npz', 'v101_102l/secondary.npz', 'v101_102l/augment.npz',
          'v101_102l/timing.csv', 'v101_102l/metrics.csv',
          *[f'v102s/results/rotations/rot{k:02}.npz' for k in range(5)]]


def roster():
    z = np.load(ROOT/'v101_102e/results/repair_oof.npz')
    h = pd.read_csv(ROOT/'v101s/results/joint_parents.csv', index_col=0).loc[z['ids']]
    assert h.index.is_unique and h.parent.is_unique and len(h) == 4577
    assert np.array_equal(h.truth.map({'Ia': 0, 'II': 1, 'Ibc': 2}), z['y'])
    assert np.array_equal(~h.quality, z['sp'])
    return h, z['y'], z['sp'], z['frozen']


def frame(file, ids, arm='H'):
    a = pd.read_csv(ROOT/file)
    return a[a.arm == arm].set_index('oid').loc[ids]


def roles(k, h):
    z = np.load(ROOT/f'v102s/results/rotations/rot{k:02}.npz')
    parts = [z[key] for key in ['tr', 'ca', 'th', 'ix']]
    all_rows = np.concatenate(parts)
    assert len(all_rows) == len(np.unique(all_rows)) and all_rows.min() >= 0
    assert set(parts[-1]) == set(np.flatnonzero(h.fold.values == k))
    return parts


def thresholds(prob, labels):
    """A conservative, tie-safe FPR rule and the inherited joint design, sparse only."""
    pos = labels == 2
    negatives = np.sort(prob[~pos])[::-1]
    fpr_cut = np.nextafter(negatives[int(len(negatives)*.02)], np.inf)
    order = np.argsort(-prob, kind='stable')
    end = np.r_[np.diff(prob[order]) != 0, True]
    tp, fp = np.cumsum(pos[order])[end], np.cumsum(~pos[order])[end]
    a = .083*tp/pos.sum()
    b = .917*fp/(~pos).sum()
    ok = (tp > 0) & (fp <= .02*(~pos).sum()) & (a >= .70*(a+b))
    if not ok.any():
        return fpr_cut, np.nextafter(1., 2.)
    return fpr_cut, prob[order][end][ok][np.argmax(tp[ok])]


def fit(out):
    check_circuit()
    h, y, sp, _ = roster()
    p = h[sp]
    m = len(p)
    z = np.load(ROOT/'v101_102j/frozen.npz')
    assert np.array_equal(p.index, z['ids'])
    feats = pd.read_csv(ROOT/'v103j/features.csv')
    vis = pd.read_csv(ROOT/'v101_102j/visits.csv')
    def side(a):
        return {key: g.set_index('oid') for key, g in a.groupby('arm')}
    F = side(feats)
    V = side(vis)
    cols = PLAN['features']
    assert not feats.duplicated(['oid', 'arm']).any()
    assert not vis.duplicated(['oid', 'arm']).any()
    assert len(cols) == 16
    train_x = F['H'].loc[h.index, cols].to_numpy(float)
    matrices = {a: F[a].loc[p.index, cols].to_numpy(float) for a in ARMS}
    rates = {a: F[a].loc[p.index, 'rate_any'].to_numpy(bool) for a in ARMS}
    idx = {a: V[a].loc[p.index, 'idx'].to_numpy(int) for a in ARMS}
    ev = []
    for seed in (186, 812):
        bank = np.load(ROOT/f'v101_102l/inference{seed}.npz')
        assert np.array_equal(bank['ids'], p.index)
        ev.append(bank['evidence'])
    ll = np.logaddexp(*ev) - np.log(2)
    # Equal library weights, no class label or threshold information used.
    sed = np.c_[np.logaddexp(ll[:, 1], ll[:, 2])-ll[:, 0], ll[:, 2]-ll[:, 1],
                ll[:, 2]-np.logaddexp(ll[:, 0], ll[:, 1])]
    results, logs, seen = {}, [], np.zeros(m, int)
    for k in range(5):
        tr, cal, th, test = roles(k, h)
        def sparse_indices(role):
            return np.flatnonzero(p.index.isin(h.index[role]) & (idx['H'] >= 0))
        ca, threshold = sparse_indices(cal), sparse_indices(th)
        te = np.flatnonzero(p.index.isin(h.index[test]))
        seen[te] += 1
        # All real training rows, including histories with missing channels.
        x = np.vstack([train_x[tr], matrices['H'], *[matrices[a][te] for a in ARMS[1:]]])
        x = encode(train_x[tr], x)
        assert np.isfinite(x).all()
        index = np.concatenate([idx['H'], *[idx[a][te] for a in ARMS[1:]]])
        rate = np.concatenate([rates['H'], *[rates[a][te] for a in ARMS[1:]]])
        base = z[f'p{k}'][np.maximum(index, 0)]
        base[index < 0] = 1/3
        lab = y[sp]
        cut = z[f'cut{k}'].item()
        for name in NAMES:
            if name in METHODS:
                s = heads(name, x, np.arange(len(tr)), y[tr], PLAN['seed'])[len(tr):]
            elif name == 'sed':
                s = np.vstack([sed, np.zeros((len(index)-m, 3))])
            else:
                s = np.zeros_like(base)
            assert np.isfinite(s).all()
            if name == 'H':
                pred, coef = base, np.zeros(7)
            else:
                pred, coef = calibrate(base, rate, s, ca, lab[ca])
            fpr, joint = thresholds(pred[threshold, 2], lab[threshold])
            log = dict(fold=k, model=name, n_train=len(tr), train_ibc=sum(y[tr] == 2),
                       sparse_train_ibc=sum(sp[tr] & (y[tr] == 2)), cal=len(ca),
                       cal_ibc=sum(lab[ca] == 2), threshold=len(threshold),
                       threshold_ibc=sum(lab[threshold] == 2), test=len(te),
                       frozen=cut, fpr=fpr, joint=joint)
            log.update(zip(['bias_cc','bias_within','rate_cc','rate_within',
                            'weight_cc','weight_within','weight_direct'], coef))
            logs.append(log)
            for j, arm in enumerate(ARMS if name != 'sed' else ['H']):
                rows = te if j == 0 else m+(j-1)*len(te)+np.arange(len(te))
                ok = index[rows] >= 0
                v = pred[rows]
                a = np.full((len(te), 7), np.nan)
                a[:, 3:6] = -1
                a[ok, :3] = v[ok]
                for c, level in enumerate((cut, fpr, joint)):
                    a[ok, c+3] = np.where(v[ok, 2] >= level, 2, v[ok, 1] > v[ok, 0])
                if name in METHODS or name == 'sed':
                    # Direct margin normalized using calibration features only, not labels.
                    a[ok, 6] = (s[rows[ok], 2]-s[ca, 2].mean())/max(s[ca, 2].std(), .05)
                results.setdefault(arm+'__'+name, np.full((m, 7), np.nan))[te] = a
        print('Completed rotation', k, 'with', len(tr), 'training parents', flush=True)
    assert np.all(seen == 1)
    prior = np.load(ROOT/'v103j/pred.npz')
    assert np.array_equal(p.index, prior['ids'])
    for arm in ARMS:
        np.testing.assert_allclose(results[arm+'__H'][:, :4], prior[arm+'__control'],
                                   equal_nan=True, atol=1.e-8)
    np.savez_compressed(out/'predictions.npz', ids=p.index.to_numpy(str), **results)
    pd.DataFrame(logs).to_csv(out/'fits.csv', index=False)
