"""Offline audit. Never open prospective outcomes or issue a live query."""
from assess_b import *
from attempt_b import adaptive
import fields_b,admit_b
from sklearn.metrics import average_precision_score
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9,equal_nan=True)
def check_data():
    sources=list(S.rglob('*.json'))
    assert len(sources)==172
    for f in sources:
        a=json.loads(f.read_text())
        if 'query' in a:
            t=f.with_suffix('.csv.gz')
            assert a['endpoint']==F.tap and '60675' in a['query']
            assert len(gzip.decompress(t.read_bytes()).splitlines())-1==a['n']
        else:
            t=f.with_suffix('.gz')
            assert hashlib.sha256(gzip.decompress(t.read_bytes())).hexdigest()==a['raw_sha256']
        assert sha(t)==a['sha256']
    a=df(R/'admission.csv');h=df(R/'sparse.csv')
    assert a.parent.is_unique and a.index.is_unique and not a.V11_eligible.any()
    assert len(a)==734 and len(h)==241 and len(h[~h.delayed])==175
    assert h.index.equals(a[a.status.eq('sparse')].index)
    for ref in [pd.read_csv(AR/'screen_exclusions.csv'),df(B.V/'inputs/identity_records.csv.gz')]:
        assert not B.veto(h,ref).any()
    assert B.veto(a,pd.read_csv(R/'screen_exclusions.csv.gz')).all()
    check=fields_b.screen(h.assign(multi_id=False))
    assert not check.block.any()
    assert not a.loc[h.index,['bts_conflict','evidence_conflict','other_index','time_error','peer_close','alias_conflict','log_dispute']].any().any()
    assert not set(h.index)&set(df(AR/'independent.csv').index)
    assert h.historical_evidence.all() and h.bound_mjd.le(END).all() and h.trigger.le(h.bound_mjd).all()
    assert h.first_alert_receipt_mjd.isna().all() and h.classification_receipt_mjd.isna().all()
    assert h.original_role.eq('test').equals(h.role.eq('test'))
    assert h.sep.le(3).all() and h.second.gt(3).all()
    assert (h.trigger+90<=END).all() and h['sparse'].all()
    late=h[h.delayed];assert len(late)==66 and (late.observed-late.trigger).between(0,180).all() and (late.log_end-late.trigger>181).all()
    q=df(R/'census.csv.gz')
    assert set(q.index[q.draw])==set(q[q.blind_frame].nsmallest(240,'random').index)==set(df(R/'blind_sample.csv').index)
    assert df(R/'disposition.csv').shape[0]==1333
    w=joblib.load(R/'new.joblib')
    x,fp=fields_b.data()
    t,d,f=V.catalogue(x,fp)
    by={k:V.matrix(g) for k,g in d.groupby('oid')};alt={k:V.matrix(g) for k,g in f.groupby('oid')}
    for oid,r in h.iterrows():
        b=by[oid];u=V.merge(b,V.unique(b,alt.get(oid,np.empty((0,4)))))
        close(b,w[oid]['base']);close(u,w[oid]['full'])
        assert B.usable(b) and not K.V.qd(b)
        assert abs(u[0,0]-r.trigger)<1e-7 and u[-1,0]<=r.trigger+90+1e-7
        assert (w[oid]['limits'][:,0]<0).all()
        for key,v in [('base',b),('full',u)]:
            z=admit_b.coverage(v,r.MWEBV)
            assert tuple(h.at[oid,key+'_'+col] for col in ['n','both','pairs','repeat'])==z
    b=U.read(R/'development.npz')
    for tag,mask in [('primary_training',~h.delayed&h.role.eq('train')),('training',h.role.eq('train')),('development',h.role.notna())]:
        data=U.read(R/(tag+'.npz'))
        assert np.array_equal(data['ids'],h.index[mask]) and np.array_equal(data['truth'],h.truth[mask])
        if tag!='development':
            assert np.array_equal(data['ids'],df(R/(tag+'.csv')).index)
            assert (data['role']=='train').all()
        for name in ['x','z']:close(data[name],b[name][:,mask])
        for i,oid in enumerate(data['ids']):
            for kind in ['base','full','limits']:
                j,k=data[kind+'_offsets'][i:i+2]
                close(data[kind][j:k],w[oid][kind])
    print('Verified 172 source receipts, identity checks, 734 dispositions, dates, measurements and disjoint exports',flush=True)
def schedules():
    h=F.history();h=h[~h.quality];t=h.truth.map(B.codes).to_numpy(int)
    curves=joblib.load(R/'histories.joblib')
    r=pd.concat([pd.read_csv(R/(s+'.csv')) for s in ['schedules','reserve']]).set_index(['object_id','mode'])
    assert r.index.is_unique and len(r)==1493*6
    q=pd.read_csv(R/'quality_added.csv')
    assert (q.drb>=.95).all() and (q.rb<.55).all() and (q.flux>=5*q.err).all() and not q.dubious.any()
    for oid,row in h.iterrows():
        w=curves[oid];a=w['events']
        assert np.all(np.diff(a[:,0])>=0) and abs(a[0,0]-row.trigger)<1e-6 and a[-1,0]<=row.trigger+90+1e-7
        close(a[np.isfinite(a[:,2])],w['full'])
        for name in MODES+['reserve']:
            v=r.loc[(oid,name)]
            idx,at=plan(a,name) if name!='reserve' else (adaptive(a),[])
            assert 0<len(idx)<=7 and idx[0]==0 and np.array_equal(np.fromstring(v.selected,sep=' ',dtype=int),idx)
            b=a[idx];z=b[np.isfinite(b[:,2])]
            assert v.spent==len(idx)-1 and v.usable==B.usable(z) and len(b)-len(z)==v.limits
            assert len(at)<2 or at[1]-at[0]>=5.
            if name=='single':assert len(set(b[:,1]))==1
            if name=='spread':assert len(set(np.floor(b[:,0])))==len(b)
    v=U.read(R/'inputs.npz');p=U.read(R/'schedule_calls.npz');u=U.read(R/'reserve.npz')
    for c in [v,p,u]:assert np.array_equal(c['ids'],h.index)
    scores=pd.read_csv(R/'schedule_metrics.csv').query("group=='enrolled'").set_index(['policy','mode'])
    for mode in MODES+['full','drb','reserve']:
        ok=v['ok_'+mode] if mode!='reserve' else r.xs('reserve',level=1).loc[h.index].usable.values
        for pol in POLS:
            a=(p if mode!='reserve' else u)[pol+'__'+mode]
            assert np.array_equal(a[:,3]>=0,ok) and np.isnan(a[~ok,:3]).all()
            m=U.metric(t,a)
            for key,val in m.items():close(float(scores.loc[(pol,mode),key]),float(val))
    print('Verified 8,958 schedules, failed exposures, abstentions and 16 policy summaries',flush=True)
def results():
    M.init()
    n=0
    for k in range(42):
        b,models=loadfit(k)
        orig=U.read(U.F/f'fold{k:02}.npz')
        ref=dict(zip(orig['keys'],orig['values']))
        for arm,spec in {**SPEC,**(MORE if k<5 else {})}.items():
            s=M.role(k,spec)
            for name,v in s.items():assert np.array_equal(b[arm+'_'+name],v)
            for pol in POLS:
                key=pol+'__'+arm
                result,c,rule=W.score(b[key+'_raw'],s)
                close(models[key],result);close(np.r_[c,rule['cut']],b[key+'_params'])
                if arm=='baseline':close(result[:len(b['ix'])],ref[pol])
                n+=1
    m=pd.read_csv(R/'metrics.csv').set_index(['group','key'])
    gates=pd.read_csv(R/'gates.csv').set_index(['group','key','metric'])
    assert len(gates)==352 and gates.index.is_unique
    saved=U.read(R/'heldout.npz')
    fresh=U.read(R/'independent_test.npz');jt=M.h.role.eq('test').values
    assert np.array_equal(fresh['ids'],M.h.index[jt])
    for key,v in collect(0,N+len(M.h)).items():
        close(v[:N],saved[key]);close(v[N:][jt],fresh[key])
    for source,table in [(saved,m),(U.read(R/'joint.npz'),pd.read_csv(R/'joint_metrics.csv').set_index(['group','key']))]:
        assert np.array_equal(source.pop('ids'),K.ids[:N])
        for key,v in source.items():
            assert np.isfinite(v).all();close(v[:,:3].sum(1),1)
            for group in ['combined','sparse']:
                j=K.group_masks()[group]
                a=U.metric(K.y[j],v[j])
                close(a['AP'],average_precision_score(K.y[j]==2,v[j,2]))
                for col,val in a.items():close(float(val),float(table.loc[(group,key),col]))
                if source is saved:
                    for col,ok in U.evaluate(a).items():assert gates.loc[(group,key,col),'passed']==ok
    for row in pd.read_csv(R/'frontier.csv').itertuples():
        table='joint_metrics' if row.views=='recovered' else 'metrics'
        scores=pd.read_csv(R/(table+'.csv')).set_index(['group','key'])
        assert row.fp_at_60==round(1410*scores.loc[('sparse',row.key),'min_fpr_60'])
        assert row.tp_at_4==scores.loc[('sparse',row.key),'tp_at_4']
    tests=pd.read_csv(R/'selection.csv')
    assert tests.advance.equals(tests[['full_support','absolute','gains','noninferior','source','transfer']].all(axis=1))
    assert pd.read_csv(R/'refits.csv').groupby(['group','key']).rep.nunique().eq(25).all()
    print('Verified 42 partitions,',n,'probability and cutoff replays, 352 gate values, joint metrics and 25 matched refits',flush=True)
def audit():
    if not __debug__:raise RuntimeError('Run with assertions')
    check_data();schedules();results()
if __name__=='__main__':audit()
