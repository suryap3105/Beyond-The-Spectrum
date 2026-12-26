"""Recompute original-parent metrics and audit disjoint roles and source evidence."""
from assess import *
from scipy.spatial import cKDTree
def main():
    C.verify(R/'plan.json');C.verify(R/'forecast_seal.json')
    h=read();y=h.truth.map(B.codes).to_numpy(int)
    assert h.clean.sum()==5057 and ((h.truth=='Ibc')&h.clean).sum()==265
    assert (h.clean==~h.conflict).all() and h.parent.is_unique and h.index.is_unique
    assert h.last_visit.le(DATE).all() and h.label_available_mjd.le(DATE).all()
    assert h.redshift_receipt.isna().all() and h.host_receipt.isna().all()
    assert (h.z_by90==h.z_bound.le(h['asof'])).all()
    assert (h.proxy_by90==(h.alert_mjd.le(h['asof'])&(h['asof']>=mjd('2024-03-20')))).all()
    assert (cKDTree(B.sky(h)).query(B.sky(h),k=2)[0][:,1]>B.LIMIT).all()
    orig,old=history()
    for earlier in [B.protected(),old,orig[orig['sample']=='future']]:assert not B.veto(h,earlier).any()
    for name0,r in json.loads((S/'records.json').read_text()).items():
        b=(S/name0).read_bytes()
        assert mjd(r['commit_time'])<=DATE and B.sha(S/name0)==r["sha256"]
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['blob']
    valid=h.clean.values&h.original.values
    hist=pd.read_csv(R/'history.csv',float_precision='round_trip').query("group=='original'").set_index('key')
    seen=set();results={};checks=0
    for rep in (False,True):
        for m,path in enumerate(outfiles(rep)):
            with np.load(path,allow_pickle=False) as bank:
                assert bank['stamp'].item()==B.sha(R/'plan.json')
                ids=[bank[k] for k in ('train','cal','cut','ids')]
                assert all(not np.intersect1d(a,b).size for a,b in itertools.combinations(ids,2))
                assert all(h.clean.values[u].all() for u in ids)
                assert all(np.array_equal(a,b) for a,b in zip(ids,roles(h,m%5,m if rep else -1)))
                assert h.calibration.values[ids[1]].all() and not h.calibration.values[ids[2]].any()
                assert len(bank['names'])==(6 if rep else 67)
                for pop in D['populations']:
                    if pop+'_train' not in bank:continue
                    t=bank[pop+'_train'];w=bank[pop+'_weight']
                    assert np.isin(t,ids[0]).all() and min(w)>0
                    ref=ids[0][h.original.values[ids[0]]]
                    expected=np.sqrt(np.bincount(y[ref],minlength=3))
                    v=np.bincount(y[t],weights=w,minlength=3)
                    assert np.allclose(v/v.sum(),expected/expected.sum())
                    if pop in ['preserve','matched','survey','spectra'] or pop.startswith('no_'):
                        for c in range(3):
                            assert np.isclose(np.average(h.Q_D.values[t][y[t]==c],weights=w[y[t]==c]),h.Q_D.values[ref][y[ref]==c].mean())
                ix=ids[-1]
                if not rep:
                    assert not seen.intersection(ix)
                    seen.update(ix)
                for key in bank['names']:
                    v=bank[key];p=v[:,:3]
                    assert np.isfinite(v).all() and np.allclose(p.sum(1),1.) and np.isin(v[:,3],[0,1,2]).all()
                    if not rep:results.setdefault(str(key),np.full((len(h),4),np.nan))[ix]=v
                    checks+=1
    assert seen==set(np.flatnonzero(h.clean)) and len(results)==len(hist)
    for key,v in results.items():
        s=metric(y[valid],v[valid])
        for f in ["enrolled","supported","Ibc","TP","FP","AP","low","FPR","precision_083","recall","balanced","loss","macro_F1","ECE"]:
            assert np.isclose(s[f],hist.loc[key,f],atol=1e-10,equal_nan=True)
    for k in ['history','later']:
        rows=pd.read_csv(R/(k+'.csv'),float_precision='round_trip')
        for a in rows.itertuples():
            assert a.gates==sum(evaluate(a._asdict()).values())
            assert a.TP+a.miss_to_Ia+a.miss_to_II+a.miss_abstain==a.Ibc
    print('Rechecked all 30 role partitions,',checks,'prediction sets and',len(hist),'common-cohort policies. No prospective outcomes used.',flush=True)
if __name__=='__main__':main()
