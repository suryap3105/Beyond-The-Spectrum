"""Offline runner. Compare re-fits in an isolated temporary directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

for env in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[env] = '1'

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve, f1_score
from fit import HERE, ROOT, ARMS, NAMES, INPUTS, fit, roster, roles
from models import check_circuit, encode
from report import report, aligned, histories
from recovery import sensitivity

SAVED = HERE/'results'
MANIFEST = HERE/'sha256.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def snapshot():
    files = [ROOT/f for f in INPUTS] + sorted(HERE.glob('*.py')) + [
        HERE/'protocol.json', HERE/'requirements.txt'] + sorted(SAVED.glob('*.*'))
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def verify(out):
    check_circuit()
    h, labels, sp, _ = roster()
    a = h[sp]
    ids, y = a.index.to_numpy(str), labels[sp]
    pos = y == 2
    source, lost, stable, _, _ = histories(ids, y)
    z = aligned(out/'predictions.npz', ids)
    fits = pd.read_csv(out/'fits.csv', float_precision='round_trip')
    metrics = pd.read_csv(out/'metrics.csv')
    visits = pd.read_csv(ROOT/'v101_102j/visits.csv')
    saved = aligned(ROOT/'v103j/pred.npz', ids)
    for arm in ARMS:
        active = visits[visits.arm==arm].set_index('oid').loc[ids].idx.to_numpy() >= 0
        np.testing.assert_allclose(z[arm+'__H'][:, :4], saved[arm+'__control'], equal_nan=True, atol=1e-8)
        for name in NAMES:
            if name == 'sed' and arm != 'H':
                continue
            v = z[arm+'__'+name]
            assert np.all(v[~active, 3:6] == -1) and np.isnan(v[~active, :3]).all()
            assert np.isfinite(v[active, :3]).all() and (v[active, :3] >= 0).all()
            np.testing.assert_allclose(v[active, :3].sum(1), 1., atol=1e-8)
            rec = fits[fits.model == name].set_index('fold').loc[a.fold]
            for col, rule in enumerate(('frozen','fpr','joint'), 3):
                expected = np.where(active, np.where(v[:, 2] >= rec[rule].to_numpy(), 2,
                                                       v[:, 1] > v[:, 0]), -1)
                assert np.array_equal(expected, v[:, col])
    for k in range(5):
        tr, ca, th, te = roles(k, h)
        assert h.parent.iloc[np.concatenate((tr, ca, th, te))].is_unique
        assert np.all(h.fold.iloc[te] == k)
    for row in metrics[metrics.population == 'sparse'].itertuples():
        v = source['compact_H'] if row.model == 'compact' else z['H__'+row.model]
        d = v[:, {'frozen':3, 'fpr':4, 'joint':5}[row.rule]]
        okay = d >= 0
        flagged = d == 2
        assert (row.tp, row.fp, row.missed69, row.always45) == (
            sum(pos & flagged), sum(~pos & flagged), sum(lost & flagged), sum(stable & flagged))
        fpr, tpr, _ = roc_curve(pos[okay], v[okay, 2], drop_intermediate=False)
        np.testing.assert_allclose([row.AP, row.low, row.macro_f1, row.tp32, row.need50],
            [average_precision_score(pos[okay], v[okay, 2]), tpr[fpr <= .02].max(),
             f1_score(y, d, average='macro', labels=[0,1,2]),
             np.rint(tpr[fpr * sum(okay & ~pos) <= 32.000001].max() * sum(okay & pos)),
             np.rint(fpr[tpr * sum(okay & pos) >= 49.999999].min() * sum(okay & ~pos))])
    for file, subset in [('missed69', lost), ('always45', stable), ('recovery_map', lost)]:
        tab = pd.read_csv(out/(file+'.csv'))
        assert tab.oid.is_unique and set(tab.oid) == set(ids[subset])
    queue = pd.read_csv(out/'review_queues.csv')
    assert not queue.oid.isin(ids[z['H__H'][:, 3] == 2]).any()
    assert not queue.duplicated(['policy','method','oid']).any()
    x = np.arange(10*16, dtype=float).reshape(10,16)
    np.testing.assert_allclose(encode(x, x), encode(x, np.vstack([x, x*1.e6]))[:10])
    print('Verified circuit, disjoint roles, support, calls, rankings, review queues and case identities.')


def main():
    if not __debug__:
        raise SystemExit('Run without -O. Verification uses assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify','reproduce'], nargs='?', default='verify')
    args = parser.parse_args()
    expected = json.loads(MANIFEST.read_text())
    actual = snapshot()
    changed = [f for f in set(expected)|set(actual) if expected.get(f) != actual.get(f)]
    if changed:
        raise RuntimeError('Changed input, code or result files: '+str(sorted(changed)))
    print('Verified', len(actual), 'hashes.', flush=True)
    verify(SAVED)
    if args.action == 'reproduce':
        with tempfile.TemporaryDirectory(dir=HERE, prefix='refit-') as tmp:
            out = Path(tmp)
            fit(out)
            report(out)
            sensitivity(out)
            verify(out)
            assert {p.name for p in out.iterdir()} == {p.name for p in SAVED.iterdir()}
            for item in sorted(out.glob('*.csv')):
                pd.testing.assert_frame_equal(pd.read_csv(item), pd.read_csv(SAVED/item.name),
                                              rtol=1e-6, atol=1e-8)
            new, original = (np.load(folder/'predictions.npz') for folder in [out, SAVED])
            assert set(new.files) == set(original.files)
            for key in new.files:
                if key == 'ids':
                    np.testing.assert_array_equal(new[key], original[key])
                else:
                    np.testing.assert_allclose(new[key], original[key], equal_nan=True, rtol=1e-6, atol=1e-8)
            new.close()
            original.close()
            print('Independent repeat matches every result table and prediction array.')


if __name__ == '__main__':
    main()
