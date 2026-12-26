"""Offline validation. Recheck sealing, lineage, role integrity, exposure deduplication, decisions and scores."""
from evaluate_d import *
from receipts import eligible_host,eligible_visits,exercise
from scipy.spatial import cKDTree
def verify():
    exercise()
    from distances_d import table
    df=table()
    disk=pd.read_csv(R/'distance_estimates.csv',index_col=0,dtype={'galaxy':str,'second_galaxy':str},float_precision='round_trip')
    pd.testing.assert_frame_equal(df,disk,check_dtype=False)
    assert not df.loc[~df.quality_pass,'priority_central_Mpc'].notna().any()
    input_count=C.verify(R/'plan.json'); second=C.verify(R/'forecast_seal.json')
    h,x,a,z=load_meta()
    assert len(h)==5057 and h.parent.is_unique and h.clean.all() and (h.label_available_mjd<=60675).all()
    assert (cKDTree(B.sky(h)).query(B.sky(h),k=2)[0][:,1]>B.LIMIT).all()
    assert (x.index==a.index).all()
    assert not z.live_eligible.any() and z.association_receipt_mjd.isna().all()
    assert not any(eligible_host(row,asof) for row,asof in zip(z.to_dict('records'),a.stop))
    j=z.distance_available
    assert z.galaxy[j].is_unique and (z.ze[j]>0).all() and (z.assoc_weight[j]>=.8).all()
    assert (z.release_bound[j]<a.trigger.min()).all() and (~z.discordant[j].astype(bool)).all()
    v=pd.read_csv(R/'candidates.csv.gz',dtype={'galaxy':str}).groupby('object_id')
    assert np.allclose(v.assoc_weight.sum()+v.null_weight.first(),1.)
    assert np.array_equal(v.galaxy.first().sort_index(),z.galaxy.dropna().sort_index())
    trace=pd.read_csv(R/'supplement.csv.gz',float_precision='round_trip').rename(columns={'channel':'source'})
    assert trace.receipt_mjd.isna().all() and not eligible_visits(trace,61375.).any()
    assert (trace.source.eq('limit')==trace.flux.isna()).all()
    assert trace.loc[trace.source.ne('limit'),'independent_error'].gt(0).all()
    assert (trace.mjd.values<=a.stop.reindex(trace.object_id).values).all()
    assert np.all(a['sparse'].reindex(trace.object_id).values)
    assert not trace.duplicated(['object_id','band','mjd']).any()
    obs=joblib.load(R/'observations.joblib')
    for (d,b,f,l,first,end),row in zip(obs,a.itertuples()):
        assert B.usable(d)==row.ok and len(d)==row.base and len(b)==row.new_detection and len(f)==row.forced and len(l)==row.limits
        for ix,part in enumerate([b,f,l]):
            for prev in [d,b,f][:ix+1]:assert novel(part,prev).all()
            assert np.all(part[:,0]<=end) and np.all(part[:,0]>=first-60)
        assert (d[:,0]<=end).all()
    print('Provenance, cutoffs and overlap checks passed',flush=True)
    y=h.truth.map(B.codes).to_numpy(int)
    files=sorted(O.glob('outer_*.npz'))+sorted(O.glob('refit_*.npz'))
    assert len(files)==30
    num=0
    for i,path in enumerate(files):
        rep=-1 if i<5 else i-5
        with np.load(path) as bank:
            assert bank['stamp'].item()==B.sha(R/'plan.json')
            tr,ca,th,ix=T.roles(h,i%5,rep)
            for key,ids in zip(['train','cal','cut','ids'],[tr,ca,th,ix]):assert np.array_equal(bank[key],ids)
            for u,v in itertools.combinations([tr,ca,th,ix],2):assert not np.intersect1d(u,v).size
            for field in bank.files:
                if field.endswith('_train'):
                    assert np.isin(bank[field],tr).all() and (bank[field[:-5]+'weight']>0).all()
            for name,par in zip(bank['names'],bank['params']):
                w=bank[name];ok=w[:,3]>=0
                assert np.allclose(w[ok,:3].sum(1),1.) and np.isnan(w[~ok,:3]).all()
                if rep<0:
                    valid=np.load(R/'merged.npz')['ok'][ix] if name.startswith('merged') else a.ok.values[ix]
                    assert np.array_equal(ok,valid)
                    assert np.allclose(w,score(bank[name+'_raw'],ok,par),equal_nan=True)
                num+=1
    print('Checked',num,'fits',flush=True)
    env=runpy.run_path(str(P/'study.py'))
    env['build']()
    g=env['build'].__globals__;ids=np.arange(len(h),len(x))
    params=json.loads((M/'parameters.json').read_text())
    res={};models={}
    with np.load(M/'unlabelled.npz') as bank:
        for key in TAGS:
            features,valid=env['matrix'](key,g['data'])
            clf=joblib.load(M/(key+'.joblib'));par=np.array(params[key]['parameters'])
            raw=T.forecast(clf,features[ids])
            res[key]=score(raw,valid[ids],par)
            if key in [FULL,'gr']:models[key]=clf,par
        env['route'](res,g['data'],ids)
        res.update(env['stress'](res,models,ids))
        assert set(res)==set(bank.files)-{'ids'}
        for name,arr in res.items():assert np.allclose(arr,bank[name],rtol=0,atol=1.e-9,equal_nan=True),name
    print("Replayed",len(res)*len(ids),"archive forecasts",flush=True)
    n=0
    outer={key:np.empty((len(h),4)) for key in res}
    for k in range(5):
        with np.load(O/f'outer_{k}.npz') as d:
            for key in outer:outer[key][d['ids']]=d[key]
    f,t,out,groups=archived()
    for tag,preds,truth,partition in [('dev',outer,y,dict(original=h.original.values,combined=h.clean.values,sparse=~h.Q_D.values)),('archive',out,t,groups)]:
        saved=pd.read_csv(R/(tag+'_metrics.csv'),float_precision='round_trip').set_index(['key','group'])
        for key,val in preds.items():
            for name,sel in partition.items():
                m=metric(truth[sel],val[sel])
                for k,v in m.items():assert np.isclose(float(saved.loc[(key,name),k]),float(v),equal_nan=True),(key,name,k)
                n+=1
    assert not json.loads((R/'readiness.json').read_text())['open_V11']
    print('Passed',n,'scorecards',input_count,'design files',second,'forecast files',flush=True)
if __name__=='__main__':verify()
