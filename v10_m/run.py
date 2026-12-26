"""Offline runner. Reproduction writes exclusively into a fresh scratch directory."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import sys, tempfile, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from sample import D,R,E,H,J,K,L,Q,C,roster
from light import prepare
from learn import fit
from policies import decide,read
from extend import extend,predict
from audit import summary
from detail import detail
from stress import stress

OUT = D/'results'


def tracked():
    inputs = [R/'v101s/results/joint_parents.csv',E/'repair_oof.npz',E/'histories.joblib',
        *[E/f'reserve_{k}.csv' for k in ('train','cal','cut','test')],
        H/'supplement.csv',H/'supplement.npz',H/'evidence.csv',J/'views.joblib',J/'frozen.npz',
        J/'measurements.csv',J/'training.csv',J/'registry.csv',C/'timed_events.csv',C/'streams.joblib',
        K/'scores.npz',K/'pred.npz',K/'visits.csv',K/'follow.npz',L/'grid186.npz',L/'metrics.csv',
        L/'augment.npz',L/'replay.npz',L/'secondary.npz',R/'v102s/results/limits.joblib',
        R/'v102c/results/features.npz',*[R/f'v102s/results/rotations/rot{k:02}.npz' for k in range(5)],
        Q/'models.py',Q/'fit.py',Q/'scores.py',Q/'report.py',Q/'protocol.json',
        *[Q/'results'/x for x in ['predictions.npz','events.csv','review_queues.csv','recovery_map.csv']]]
    return sorted([*inputs,*D.glob('*.py'),D/'protocol.json',D/'extension.json',D/'requirements.txt',
                   D/'sdk_check.json',*(D/'archive').glob('*'),*OUT.glob('*'),*(D/'timing').glob('*')])


def hashes():
    ans = {}
    for p in tracked():
        with p.open('rb') as stream:
            ans[p.relative_to(R).as_posix()] = hashlib.file_digest(stream,'sha256').hexdigest()
    return ans


def check(out):
    h,Y,sp,dense,ids,m = read(out)
    e = pd.read_csv(out/'events.csv',index_col='oid').loc[ids]
    d = pd.read_csv(out/'remaining52.csv')
    assert len(d)==52 and set(d.oid)==set(e.index[e.target])
    assert (d.group=='always_Ia').sum()==38
    calls = np.load(out/'decisions.npz')
    tbl = pd.read_csv(out/'automatic.csv')
    assert len(tbl)==len(calls.files)-1
    pos = Y[sp]==2
    ref = m['H'][:,3]==2
    assert sum(ref&pos)==9 and sum(ref&~pos)==12
    for r in tbl.itertuples():
        sel = calls[r.model+'__'+r.rule]
        assert (r.tp,r.fp,r.target52)==(sum(sel&pos),sum(sel&~pos),sum(sel&e.target))
        assert r.fp-12==r.new_fp-r.removed_fp and r.tp-9==r.new_tp-r.lost_tp
    chosen = calls['bound_all90__add']
    assert np.all(chosen[ref]) and np.array_equal(chosen&~ref,e.bound90_new)
    assert np.array_equal(e.bound90_votes,np.load(out/'stress.npz')['exceeds'].sum(0))
    assert np.array_equal(np.load(out/'queues.npz')['ids'],ids)
    assert np.all(np.load(out/'queues.npz')['consensus__42'][ref]==0)
    assert (pd.read_csv(out/'training.csv').nearest_arcsec>3).all()
    assert np.array_equal(e.H_attempts+e.extra_attempts_90,e.all90_attempts)
    for k in range(5):
        from quantum import states,project,EDGES
        z = np.load(out/f'check{k}.npz')
        vec = states(z['angles'],EDGES['ring'])
        np.testing.assert_allclose(vec,z['state'],atol=1.e-12)
        np.testing.assert_allclose(project(vec),z['observable'],atol=1.e-12)
    assert max(json.loads((D/'sdk_check.json').read_text())['max_abs'].values())<1.e-10
    print('Verified decisions, parent identities, costs and quantum checks',flush=True)


def build(out):
    h,_,sp,_ = roster()
    prepare(h,sp,out)
    fit(out)
    fit(out,quantum=True)
    decide(out)
    extend(out)
    predict(out)
    summary(out)
    detail(out)
    stress(out)
    check(out)


def compare(out):
    assert sorted(p.name for p in out.iterdir())==sorted(p.name for p in OUT.iterdir())
    for path in OUT.glob('*'):
        test = out/path.name
        if path.suffix=='.npz':
            with np.load(path) as a,np.load(test) as b:
                assert set(a.files)==set(b.files)
                for k in a.files:
                    if a[k].dtype.kind in 'fc':
                        if path.stem in ('classical','quantum'):
                            np.testing.assert_array_equal(a[k][:,[3,4,5,10]],b[k][:,[3,4,5,10]])
                        np.testing.assert_allclose(a[k],b[k],rtol=2.e-6,atol=2.e-6,err_msg=str(path)+k)
                    else:
                        np.testing.assert_array_equal(a[k],b[k])
        else:
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(test),rtol=2.e-6,atol=2.e-6)
    print('Reproduced every main result table and numerical archive.')


def compare_timing(out):
    from timeline import timeline
    with tempfile.TemporaryDirectory(prefix='timing_m_',dir=D) as tmp:
        timeline(out,Path(tmp))
        for p in (D/'timing').glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(Path(tmp)/p.name),rtol=2.e-7,atol=1.e-8)
    print('Reproduced the timing and case summaries.')


if __name__=='__main__':
    action = sys.argv[1] if len(sys.argv)>1 else 'verify'
    path = D/'sha256.json'
    if action=='seal':
        check(OUT)
        path.write_text(json.dumps(hashes(),indent=2,sort_keys=True))
    elif action in ('verify','reproduce','timing'):
        expected = json.loads(path.read_text())
        actual = hashes()
        bad = [k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k)]
        if bad:
            raise ValueError(bad)
        print('All',len(actual),'file digests match.',flush=True)
        check(OUT)
        if action=='reproduce':
            with tempfile.TemporaryDirectory(prefix='verify_m_',dir=D) as tmp:
                build(Path(tmp))
                compare(Path(tmp))
                compare_timing(Path(tmp))
        if action=='timing':
            compare_timing(OUT)
    else:
        raise ValueError('Choose verify, reproduce or timing.')
