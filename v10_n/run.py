"""Offline build in a temporary directory and independent consistency checks."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import sys,json,hashlib,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import stdtr
from cohorts import D,R,OUT,K,J,L,C,S,I,roster,roles,joblib,prepare,thin
from physical import make_bank,likelihoods,evidence,t4
from signals import signals
from inference import estimate
from evaluate import report,at_budget
from supplement import compute_prefix,extra
from evsi import run as scheduler,plan
from unions import unions


def hashes():
    src=[I/'identity_records.csv.gz',I/'yse_dr1_zenodo.tar.gz',R/'v101s/results/joint_parents.csv',
          R/'v101s/results/frame.csv.gz',R/'v101s/results/stream.joblib',K/'scores.npz',K/'pred.npz',
          K/'visits.csv',J/'views.joblib',J/'frozen.npz',C/'streams.joblib',S/'hosts.csv',S/'limits.joblib',
          *[S/f'rotations/rot{k:02d}.npz' for k in range(5)],R/'v102c/results/features.npz',
          R/'v101_102e/results/repair_oof.npz',*[R/'v101_102e/results'/f'reserve_{role}.csv' for role in ['train','test','cal','cut']],
          R/'v10_m/results/remaining52.csv',R/'v10_m/sample.py',R/'v10_m/light.py',R/'v10_m/protocol.json',
          R/'v10_qml/fit.py',R/'v10_qml/models.py',R/'v10_qml/protocol.json',L/'grid186.npz',
          L/'parameters186.csv',*list((L/'sources').glob('*.gz'))]
    paths=src+list(D.glob('*.py'))+[D/'protocol.json',D/'extensions.json',D/'requirements.txt']
    paths+=list((D/'responses').glob('*'))+list(OUT.glob('*'))
    m={}
    for p in sorted(paths):
        with p.open('rb') as stream:m[p.relative_to(R).as_posix()]=hashlib.file_digest(stream,'sha256').hexdigest()
    return m


def audit(out):
    h,Y,sp,_=roster()
    assert len(h)==4577 and sp.sum()==1493 and np.bincount(Y[sp]).tolist()==[1165,245,83]
    te=np.concatenate([roles(k,h)[-1] for k in range(5)])
    np.testing.assert_array_equal(np.sort(te),np.arange(len(h)))
    m=pd.read_csv(out/'matched.csv',index_col='oid')
    assert m.index.is_unique and not m.match_ztf.any() and not m.nonunique.any()
    pool=pd.read_csv(out/'ssl_pool.csv')
    assert pool.oid.is_unique and not pool.oid.isin(h.index).any() and not pool.oid.isin(m.index).any()
    ids=pool[pool.oid.isin(pd.read_csv(out/'yse_screen.csv').oid)].oid
    assert pd.read_csv(out/'yse_screen.csv',index_col='oid').loc[ids].ssl_ok.all()
    base,full,limits,dense,views,_=joblib.load(out/'observed.joblib')
    for o,a in views.items():
        d=a['C'];e=a['E']
        assert d[-1,0]>=max(e[:,0]) and set(map(tuple,d))<=set(map(tuple,a['B']))
        assert set(map(tuple,e))<=set(map(tuple,a['A']))
        pattern=base[m.at[o,'donor']][:,:2].copy()
        pattern[:,0]-=pattern[0,0]
        np.testing.assert_array_equal(thin(a['B'],pattern),d)
        # Prefix consistency without seeing later measurements.
        short=a['B'][:5]
        np.testing.assert_array_equal(thin(short,pattern),np.array([v for v in d if tuple(v) in set(map(tuple,short))]))
    allowed=[set(h.index[roles(k,h)[0]]) for k in range(5)]
    for o,(source,d) in dense.items():
        assert source in allowed[h.at[o,'fold']] and pd.notna(h.at[o,'spec_obs'])
        assert set(map(tuple,d))<=set(map(tuple,full[o]))
    assert np.allclose(t4(np.linspace(-100,100,501)),stdtr(4,np.linspace(-100,100,501)),atol=1.e-14,rtol=0)
    b=np.load(out/'bank.npz')['flux'].transpose(1,2,0).copy()
    scores=pd.read_csv(out/'likelihoods.csv').set_index(['oid','arm'])
    for o in h.index[::277]:
        r=base[o]
        v=evidence(b,r,limits[o],h.at[o,'MWEBV'],r[0,0])
        np.testing.assert_allclose(v,scores.loc[(o,'initial')].values[1:16],rtol=2.e-8,atol=2.e-8)
    u=np.ones((3,5))/5; mu=np.ones_like(u)
    value,information,_=plan(np.array([.6,.25,.15]),u,mu,.5,.25)
    assert abs(value)<1.e-10 and abs(information)<1.e-10
    assert at_budget(np.array([True,False]),np.array([1.,1.]),0)==0
    results=pd.read_csv(out/'metrics.csv')
    information=np.load(out/'information.npz')
    assert np.array_equal(information['yse_ids'],m.index)
    for l in 'ABCDEF':
        z=information['yse_'+l]
        assert len(z)==len(m) and np.isfinite(z).all()
        np.testing.assert_allclose(z[:,:3].sum(1),1.)
    np.testing.assert_allclose(information['yse_C'][m.additional==0],information['yse_E'][m.additional==0])
    raw=pd.read_csv(out/'sparse_scores.csv')
    assert not raw.duplicated(['oid','model']).any()
    for key,r in raw.groupby('model'):
        s=results[(results.group=='sparse')&(results.model==key)].iloc[0]
        r=r.set_index('oid').loc[h.index[sp]]
        pos=Y[sp]==2
        assert s.TP==sum((r.decision==2)&pos) and s.FP==sum((r.decision==2)&~pos)
        for n in [12,32,56]:
            scores=r.score.to_numpy()
            order=np.argsort(-scores,kind='stable')
            valid=order[np.isfinite(scores[order])]
            tied=np.r_[scores[valid][:-1]!=scores[valid][1:],True]
            tp=np.cumsum(pos[valid]); fp=np.cumsum(~pos[valid])
            assert max(tp[(fp<=n)&tied],default=0)==s['tp'+str(n)]
    guard=np.load(out/'controls.npz')['guarded_host']
    ref=np.load(out/'estimates.npz')['joint'][:len(h)][sp]
    available=pd.read_csv(out/'hosts.csv',index_col=0).loc[h.index[sp]].active.values
    np.testing.assert_allclose(guard[~available,:5],ref[~available,:5],rtol=2.e-6,atol=2.e-6)
    changes=pd.read_csv(out/'changes.csv')
    assert (changes.tp-9==changes.new_tp-changes.lost_tp).all()
    assert (changes.fp-12==changes.new_fp-changes.removed_fp).all()
    assert not pd.read_csv(out/'schedule.csv').duplicated(['oid','method']).any()
    print('Passed identity, timing, support, simulation, fallback, score and budget checks.')


def build(out):
    prepare(out)
    make_bank(out)
    likelihoods(out)
    signals(out)
    estimate(out)
    report(out)
    compute_prefix(out)
    extra(out)
    scheduler(out)
    unions(out)
    audit(out)


def compare(out):
    assert set(f.name for f in out.iterdir())==set(f.name for f in OUT.iterdir())
    for a in OUT.iterdir():
        b=out/a.name
        if a.suffix=='.npz':
            x,y=np.load(a),np.load(b)
            assert set(x.files)==set(y.files)
            for k in x.files:
                if x[k].dtype.kind in 'fc':
                    np.testing.assert_allclose(x[k],y[k],rtol=2.e-6,atol=2.e-6)
                else:np.testing.assert_array_equal(x[k],y[k])
        elif a.suffix=='.csv':
            pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),rtol=2.e-6,atol=2.e-6)
        elif a.suffix=='.joblib':
            assert joblib.hash(joblib.load(a))==joblib.hash(joblib.load(b))
    print('All results reproduced.')


if __name__=='__main__':
    cmd=sys.argv[1] if len(sys.argv)>1 else 'verify'
    seal=D/'sha256.json'
    if cmd=='seal':
        audit(OUT);seal.write_text(json.dumps(hashes(),sort_keys=True,indent=2))
    elif cmd in ('verify','reproduce'):
        data=hashes();expected=json.loads(seal.read_text())
        assert data==expected,[p for p in set(data)|set(expected) if data.get(p)!=expected.get(p)]
        print('Verified',len(data),'digests.')
        audit(OUT)
        if cmd=='reproduce':
            with tempfile.TemporaryDirectory(dir=D,prefix='rebuild_') as work:
                build(Path(work));compare(Path(work))
    else:raise ValueError('Choose verify or reproduce')
