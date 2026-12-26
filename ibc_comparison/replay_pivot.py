"""Independent end-to-end replay of the saved candidate from native detections."""
from candidate import *
from joblib import Parallel,delayed
from fits import thin


def test(survey,info,visits,checks):
    model=Candidate(survey)
    p=model.predict(visits,info)
    assert list(p.index)==list(visits) and (p>=0).all().all()
    if checks:
        # Unsorted input, extra late detection, no-z suppression, missing and invalid z.
        ids=info.index[:8]
        subset={k:visits[k] for k in ids}
        q=info.loc[ids]
        late={k:np.vstack([[v[0,0]+92,0,1.e8,10.],v[::-1]]) for k,v in subset.items()}
        np.testing.assert_allclose(model.predict(late,q),p.loc[ids],atol=1e-10,rtol=0)
        ref=model.predict(subset,q,no_z=True)
        for g in [q.drop(columns='z'),q.assign(z=10.),q.assign(z=np.nan)]:
            np.testing.assert_allclose(model.predict(subset,g),ref,atol=1e-10,rtol=0)
        sets={k:visits[k] for k in info.index[:1]}
        np.testing.assert_allclose(model.predict(sets,q.iloc[:1]),p.loc[list(sets)],atol=1e-10,rtol=0)
        k=ids[0]
        for bad in (np.array([[1.,0,1.,0.]]),np.array([[1.,0,1.,2.]]),np.empty((0,4))):
            try:
                model.predict({k:bad},q.iloc[:1])
            except ValueError:
                continue
            raise AssertionError('Invalid photometry accepted')
        t=model.predict({k:thin(v,k) for k,v in subset.items()},q)
        ref.to_csv(CACHE/f'check_blind_{survey}.csv',index_label='parent')
        t.to_csv(CACHE/f'check_thin_{survey}.csv',index_label='parent')
    print(survey,len(p),flush=True)
    return p


def run():
    p,c=meta()
    jobs=[]
    for s in ('ATLAS','ZTF'):
        d=p.query("survey==@s and status=='later'")[['ext0','ext1','z']]
        for i,ix in enumerate(np.array_split(d.index.to_numpy(),1 if s=='ATLAS' else 5)):
            jobs.append(delayed(test)(s,d.loc[ix],{k:c[k] for k in ix},i==0))
    r=pd.concat(Parallel(n_jobs=3)(jobs))
    assert r.index.is_unique and len(r)==3414
    r.to_csv(CACHE/'replay.csv',index_label='parent')


if __name__=='__main__':
    run()
