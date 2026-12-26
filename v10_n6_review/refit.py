"""Use N6's original estimators and nesting. Keep per-rotation external predictions."""
import hashlib

import numpy as np
import pandas as pd
from scipy.special import logit

import core6 as c
from features import ARCHIVE
from tail6 import common, member, model, names, propose, tuning


def rotation(oid):
    return int(hashlib.sha256(("n6-review/"+oid).encode()).hexdigest(),16) % 5


def fit_one(data, seed, capture=False):
    roles = c.table(c.V/"roles.csv")
    dense = roles[roles.quality & roles.role.eq("crossfit")]
    parts = c.table(ARCHIVE/"partitions.csv")
    ids = parts.index
    assert data.index.equals(dense.index.append(ids))
    ext = parts.role.eq("external").to_numpy()
    train = parts.role.eq("crossfit").to_numpy()
    fold = parts.fold.fillna(-1).to_numpy()
    assert np.array_equal(ext, fold < 0)
    outer, inner = parts.outer.to_numpy(), parts.inner.to_numpy()
    hashed = np.array([member(o) for o in ids])
    assert np.array_equal(outer,hashed%4) and np.array_equal(inner,hashed//4%3)
    y = roles.truth.reindex(ids).eq("Ibc").to_numpy()
    h_train = c.table(c.V/"H_oof.csv").score.reindex(ids).to_numpy(copy=True)
    h_ext = pd.concat([pd.read_csv(c.V/"historical_H.csv.gz"),pd.read_csv(c.T/"H_external.csv.gz")])
    h_ext = h_ext.pivot(index="oid",columns="rotation",values="Ibc").loc[ids[ext]]
    chosen = np.array([rotation(o) for o in ids[ext]])
    cuts = np.load(c.R/"v101_102j/frozen.npz")
    supported = (data.sn3.ge(2) & data.nights.ge(2))
    assert supported.loc[dense.index].all()
    rng = np.random.default_rng(seed)
    sample = rng.choice(np.arange(len(dense)),len(dense))
    x = data[common]
    labels = np.r_[dense.y.to_numpy(),np.full(len(ids),-1)]
    prob = model(x,labels,sample,np.arange(len(dense),len(x)),seed=seed,trees=80)
    cc = 1-prob[:,0]
    env = np.clip(prob[:,2]/np.maximum(1.e-9,cc),0,1)
    a = data.loc[ids]
    aux = np.c_[np.log1p(a.n), np.log1p(a.span), np.log1p(a.snr.clip(lower=0)),
                a.color.fillna(0), a.color.isna(), a.err.fillna(.6), a.peak_sd.fillna(20),
                a.pairs.fillna(0), a.r_fade.fillna(0), a.r_dm15.isna()]
    aux = np.nan_to_num(aux,nan=0,posinf=30,neginf=-30)
    z = np.c_[aux,np.sqrt(cc*(1-cc)),np.sqrt(env*(1-env))]
    if capture:
        fields = c.table(ARCHIVE/"residual_inputs.csv.gz").columns
        c.save(x.reset_index(names="oid"),"static_inputs.csv.gz")
        c.save(pd.DataFrame(aux,index=ids,columns=fields).reset_index(),"residual_inputs.csv.gz")
        c.save(pd.DataFrame({"oid":ids[ext],"rotation":chosen}),"external_rotations.csv")

    methods = names + ["half_"+k for k in names[1:11]]
    sums = np.zeros((len(ids),len(methods)))
    single = np.zeros((ext.sum(),len(methods)))
    offsets = np.zeros((len(ids),10))
    region = np.full(len(ids),"NA",dtype="U3")
    seen = np.zeros(len(ids),int)
    logs = []
    for k in range(5):
        h_train[ext] = h_ext[k]
        usable = supported.loc[ids].to_numpy() & np.isfinite(h_train)
        h = np.where(np.isfinite(h_train),logit(h_train.clip(.0001,.9999)),-12)
        for j in range(5):
            group = train & (fold == k)
            tr = np.flatnonzero(group & (outer != j))
            idx = np.flatnonzero(group & (outer == j) if j<4 else ((fold==k) & ~train) | ext)
            assert not np.intersect1d(tr,idx).size
            v = np.zeros((len(tr),len(names)))
            for b in range(3):
                left = inner[tr]==b
                v[left] = propose(z,h,cc,env,usable,y,tr[~left],tr[left],rng)[0]
            scale, pick = tuning(h[tr],y[tr],v)
            d, reg = propose(z,h,cc,env,usable,y,tr,idx,rng)
            adj = d*scale
            adj[:,11] = adj[:,pick]
            adj[:,12] = np.where((h_train[idx]>=cuts["cut"+str(k)]) | ~usable[idx],0,np.maximum(0,adj[:,11]))
            scores = h[idx,None] + np.c_[adj,.5*d[:,1:11]]
            weight = np.where(ext[idx],.2,1.)[:,None]
            sums[idx] += weight*scores
            offsets[idx] += weight*d[:,1:11]
            seen[idx] += 1
            if j == 4:
                assert np.array_equal(idx[ext[idx]],np.flatnonzero(ext))
                single[chosen==k] = scores[ext[idx]][chosen==k]
            region[idx[~ext[idx]]] = reg[~ext[idx]]
            logs.append(dict(seed=seed,rotation=k,block=j,n=len(tr),pos=sum(y[tr]),choice=names[pick],
                             **dict(zip(names[1:11],scale[1:11]))))
    assert np.array_equal(seen,np.where(ext,5,1))
    out = pd.DataFrame(sums,columns=methods)
    out["seed"],out["oid"],out["region"] = seed,ids,region
    out["CC_raw"],out["env_raw"] = cc,env
    out["evidence"] = logit(prob[:,2].clip(.0001,.9999))
    for i,key in enumerate(names[1:11]):
        out["raw_"+key] = offsets[:,i]
    one = pd.DataFrame(single,columns=methods)
    one["seed"],one["oid"] = seed,ids[ext]
    return out,one,logs,sample


def repeat(saved, repaired):
    archived = pd.read_csv(ARCHIVE/"scores.csv.gz")
    previous = pd.read_csv(ARCHIVE/"sample_indices.csv.gz").set_index("seed")
    rows, external, training = [], [], []
    for seed in sorted(archived.seed.unique()):
        ref = archived[archived.seed.eq(seed)].reset_index(drop=True)
        if seed == 661020:
            original, _, _, _ = fit_one(saved,seed)
            original["region"] = original.region.replace("NA",np.nan)
            pd.testing.assert_frame_equal(original[ref.columns],ref,rtol=1e-8,atol=1e-10)
            print("Original estimator parity passed",flush=True)
        out, one, logs, sample = fit_one(repaired,seed,seed==661020)
        assert np.array_equal(sample,previous.loc[seed])
        assert out.oid.equals(ref.oid)
        np.testing.assert_allclose(out.H,ref.H,atol=1e-10)
        rows.append(out[ref.columns])
        external.append(one)
        training.extend(logs)
        print("Refitted",seed,flush=True)
    assert len(rows) == 20
    c.save(pd.concat(rows),"scores.csv.gz")
    c.save(pd.concat(external),"single_rotation_scores.csv.gz")
    c.save(training,"training.csv")
