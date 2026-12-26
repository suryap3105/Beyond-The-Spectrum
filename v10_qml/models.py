"""Small exact quantum feature map, matched controls and shared probability calibration."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

METHODS = ('logistic', 'trees', 'lgbm', 'mlp', 'rbf', 'product', 'quantum')
KERNELS = ('rbf', 'product', 'quantum')


def encode(train, x):
    """Reliability zero means unmeasured. Feature statistics always come from train."""
    def weights(a):
        a = a.copy()
        a[:, 12:] = np.nan_to_num(a[:, 12:], nan=0.)
        return a
    a = weights(train)
    median = np.nan_to_num(np.nanmedian(a, axis=0))
    a = np.where(np.isfinite(a), a, median)
    b = weights(x)
    b = np.where(np.isfinite(b), b, median)
    return np.clip((b - a.mean(0)) / np.maximum(a.std(0), 1e-6), -3., 3.)


def states(x, entangle=True):
    """Exact real amplitudes. Wire zero is the most significant bit."""
    n = x.shape[1] // 2
    assert x.shape[1] == 2*n and n >= 3
    a = x * (np.pi / 8)  # half angles of RY
    out = np.ones((len(x), 1))
    for j in range(n):
        z = a[:, j:j+1]
        out = np.stack((out*np.cos(z), out*np.sin(z)), axis=-1).reshape(len(x), -1)
    if entangle:
        indices = np.arange(2**n)
        for j in range(n):
            pair = (1 << j) | (1 << ((j+1) % n))
            out[:, (indices & pair) == pair] *= -1
    for j in range(n):
        z = a[:, n+j, None, None]
        c, s = np.cos(z), np.sin(z)
        v = out.reshape(len(x), 2**j, 2, -1)
        u, w = v[:, :, 0, :], v[:, :, 1, :]
        v[:, :, 0, :], v[:, :, 1, :] = c*u-s*w, s*u+c*w
    np.testing.assert_allclose(np.einsum('ij,ij->i', out, out), 1., atol=2e-13, rtol=0)
    return out


def kernel(name, x, train):
    if name == 'rbf':
        scale = 1 / max(1e-8, x.shape[1] * x[train].var())
        norm = np.einsum('ij,ij->i', x, x)
        dist = norm[:, None] + norm[train] - 2 * (x @ x[train].T)
        return np.exp(-scale * np.maximum(dist, 0))
    assert name in ('product', 'quantum')
    psi = states(x, entangle=name == 'quantum')
    return np.square(psi @ psi[train].T)


def heads(name, x, train, labels, seed):
    """Three binary tasks. Only train labels enter. Return one margin per task."""
    tasks = [(labels != 0, labels >= 0), (labels == 2, labels != 0),
             (labels == 2, labels >= 0)]
    out = []
    if name in KERNELS:
        gram = kernel(name, x, train)
    for j, (target, subset) in enumerate(tasks):
        rows = train[subset]
        y = target[subset].astype(int)
        assert np.bincount(y, minlength=2).min() > 1
        if name in KERNELS:
            k = gram if subset.all() else gram[:, subset]
            clf = SVC(kernel='precomputed', C=1., class_weight='balanced')
            score = clf.fit(k[rows], y).decision_function(k)
        else:
            common = dict(random_state=seed+j, class_weight='balanced')
            if name == 'trees':
                clf = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=8,
                                           max_features=.75, n_jobs=1, **common)
            elif name == 'lgbm':
                clf = LGBMClassifier(n_estimators=75, num_leaves=9, min_child_samples=25,
                                    learning_rate=.05, reg_lambda=2., n_jobs=1,
                                    verbosity=-1, deterministic=True, force_col_wise=True, **common)
            elif name == 'logistic':
                clf = LogisticRegression(C=1., max_iter=1000, **common)
            elif name == 'mlp':
                # sklearn 1.5 MLP has no class weights. Resample training indices only.
                rng = np.random.default_rng(seed+j)
                idx = np.concatenate([rng.choice(np.flatnonzero(y == c), len(y)//2)
                                      for c in (0, 1)])
                rows, y = rows[idx], y[idx]
                clf = MLPClassifier(hidden_layer_sizes=(12,), alpha=2., max_iter=600,
                                    random_state=seed+j, tol=.0005)
            else:
                raise ValueError(name)
            clf.fit(x[rows], y)
            if name == 'logistic':
                score = clf.decision_function(x)
            else:
                score = logit(np.clip(clf.predict_proba(x)[:, 1], .001, .999))
        out.append(score)
    return np.column_stack(out)


def calibrate(base, rate, margins, ca, labels):
    """Partially pooled intercepts. A common scale per binary task, zero = no update."""
    b = np.clip(base, 1e-12, 1.)
    broad = np.log((b[:, 1]+b[:, 2])/b[:, 0])
    within = np.log(b[:, 2]/b[:, 1])
    r = rate.astype(float) - rate[ca].mean()
    z = (margins - margins[ca].mean(0)) / np.maximum(margins[ca].std(0), .05)
    z = np.clip(z, -3, 3)
    def logits(v, idx):
        a = broad[idx] + v[0] + r[idx]*v[2] + z[idx, 0]*v[4]
        c = within[idx] + v[1] + r[idx]*v[3] + z[idx, 1]*v[5]
        # Reconstruct log odds relative to Ia. Direct correction can overturn either split.
        return np.column_stack([np.zeros_like(a), a-np.logaddexp(0, c),
                                a-np.logaddexp(0, -c)+z[idx, 2]*v[6]])
    def objective(v):
        p = softmax(logits(v, ca), axis=1)
        return -np.log(p[np.arange(len(ca)), labels]).sum() + np.dot(
            v*v, [2., 2., 5., 5., 4., 4., 4.])
    fit = minimize(objective, np.zeros(7), method='L-BFGS-B',
                   bounds=[(-1.5, 1.5)]*4+[(0., 1.)]*3)
    if not fit.success:
        raise RuntimeError(fit.message)
    return softmax(logits(fit.x, slice(None)), axis=1), fit.x


def check_circuit():
    """Independent dense-matrix reference, closed-form product control and PSD test."""
    x = np.random.default_rng(174).normal(size=(9, 16))
    psi = states(x)
    for angles, actual in zip(x[:3]*np.pi/4, psi):
        a = np.eye(256)[0]
        for layer in range(2):
            gate = np.ones((1, 1))
            for z in angles[layer*8:layer*8+8]/2:
                c, s = np.cos(z), np.sin(z)
                gate = np.kron(gate, [[c, -s], [s, c]])
            a = gate @ a
            if layer == 0:
                for b in range(len(a)):
                    bits = format(b, '08b')
                    a[b] *= (-1)**sum(bits[j] == bits[j-1] == '1' for j in range(8))
        np.testing.assert_allclose(a, actual, atol=1e-12)
    train = np.arange(len(x))
    phase = (x[:, :8]+x[:, 8:])*np.pi/8
    expected = np.prod(np.cos(phase[:, None]-phase[None, :])**2, axis=2)
    np.testing.assert_allclose(kernel('product', x, train), expected, atol=1e-12)
    for method in KERNELS:
        k = kernel(method, x, train)
        np.testing.assert_allclose(k, k.T, atol=1e-12)
        np.testing.assert_allclose(k.diagonal(), 1., atol=1e-12)
        assert np.linalg.eigvalsh(k).min() > -1e-10
    assert np.max(abs(kernel('quantum', x, train)-expected)) > .01
