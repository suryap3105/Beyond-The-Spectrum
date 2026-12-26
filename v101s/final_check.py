"""Verify both stages and the additional historical evidence without opening any new outcomes."""
from extension import *
import extension as Z
from broker_s import load_raw
def check():
    for n in ['design','forecast','outside','joint']:C.verify(R/(n+'_seal.json'))
    Z.init()
    h=Z.h;y=Z.y;q=Z.q
    assert h.index.equals(df(R/'joint_parents.csv').index) and len(h)==4577 and sum(~q)==1493
    assert sum(~h.old)==1031 and sum(~h.old&~q)==896 and sum(~h.old&~q&(y==2))==25
    assert sum(y==2)==213 and sum((y==2)&~q)==83
    assert np.isfinite(h.bound).all() and h.bound.le(B.DATE).all() and h.trigger.le(h.bound).all()
    assert h.classification_receipt_mjd.isna().all()
    raw,ids=load_raw()
    assert len(set(ids))==len(ids)==567 and len(raw)==11898
    assert sum(df(R/'timing_followup.csv').earlier_than_record)==6
    new=h.iloc[Z.n:]
    assert (new.spec_obs-new.trigger).between(0,180).all() and new.spec_record.ge(new.trigger).all()
    with np.load(R/'joint_gr.npz') as a:
        assert np.array_equal(h.index,a['ids']) and np.allclose(a['gr'],Z.x,equal_nan=True)
    with np.load(R/'outside_forecasts.npz') as a:
        assert np.array_equal(new.index,a['ids'])
        for name,params in json.loads((M/'calibration.json').read_text()).items():
            rawp=T.forecast(joblib.load(M/(name+'.joblib')),Z.x[Z.n:])
            assert np.allclose(a[name],E.score(rawp,np.array(params)),rtol=0,atol=1.e-9)
    scores={};seen=[]
    for k in range(30):
        with np.load(X/f'rot{k:02}.npz') as a:
            idx=a['ix']
            splitcheck([a['tr'],a['ca'],a['th'],idx])
            assert max(a['ca'])<Z.n and max(a['th'])<Z.n
            for u,v in zip(['tr','ca','th','ix'],roles(h,k%5)):assert set(a[u])<=set(v)
            for key in a['names']:
                assert np.allclose(a[key][:,:3].sum(axis=1),1.) and (a[key][:,3]>=0).all()
                if k<5:scores.setdefault(str(key),np.empty((len(h),4)))[idx]=a[key]
            if k<5:seen.extend(idx)
    assert sorted(seen)==list(range(len(h)))
    met=pd.read_csv(R/'joint_metrics.csv').set_index(['key','group'])
    for key,val in scores.items():
        for group,mask in [('combined',np.ones(len(h),bool)),('sparse',~q),('main_sparse',~q&(np.arange(len(h))<Z.n)),('outside_sparse',~q&(np.arange(len(h))>=Z.n))]:
            for name,v in metric(y[mask],val[mask]).items():assert np.isclose(met.loc[(key,group),name],v,equal_nan=True)
    assert pd.read_csv(R/'joint_refits.csv').rep.nunique()==pd.read_csv(R/'additive_refits.csv').rep.nunique()==25
    assert pd.read_csv(R/'followup.csv').total.sum()==19547
    assert not met.passes.any()
    print('Verified 4,577 joint parents, 30 joined rotations, 5,586 cross-source forecasts, both additional paired refit sets and 20 joined scorecards.')
if __name__=='__main__':check()
