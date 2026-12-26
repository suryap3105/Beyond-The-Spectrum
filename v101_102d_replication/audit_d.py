"""Offline independent checks for the D replication. No live requests and no outcome acquisition."""
from common_d import *
from sklearn.metrics import average_precision_score
def close(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=True)
def sources():
    for key in ['enrollment','linkage','photometry','predictions','packet']:check(key)
    receipt=list(S.rglob('*.json'))
    batch=set();n=0
    for f in receipt:
        m=json.loads(f.read_text());kind=f.parent.name
        suffix={'frames':'.bin','gcn':'.tar.gz','tap':'.csv.gz'}.get(kind,'.gz')
        if 'query' in m:suffix='.csv.gz'
        path=f.with_suffix(suffix);assert sha(path)==m['sha256']
        if 'query' in m:
            assert ('61040' in m['query'] if kind=='tap' else '60675' in m['query'])
            raw=gzip.decompress(path.read_bytes());assert len(raw.splitlines())==m['n']+1
        if kind=='alerts':
            ids=set(m['params']['objectId'].split(','))
            assert not batch&ids;batch.update(ids)
            v=json.loads(gzip.decompress(path.read_bytes()))
            assert m['retained']==len(v)<=m['returned']
            assert all(r['i:objectId'] in ids and float(r['i:jd'])-2400000.5<END for r in v)
            n+=len(v)
        if kind=='frames':assert m['length']==path.stat().st_size and m['length']>10000
    assert batch==set(dload('requests').index) and n==73826
    frames=pd.read_csv(R/'frame_checks.csv');assert len(frames)==34 and frames.dp_id.is_unique
    assert frames.width.gt(0).all() and frames.height.gt(0).all()
    assert all(sha(S/'frames'/(r.dp_id.replace(':','_')+'.bin'))==r.sha256 for r in frames.itertuples())
    products=pd.read_csv(R/'products.csv');assert sum(products.status=='verified_1D')==2
    print('Verified',len(receipt),'source digests, five study locks, 34 raw frames and two 1-D products',flush=True)
def membership():
    draw=dload('draw');x=dload('requests');h=dload('observations');q=dload('verified')
    assert len(draw)==4000 and len(x)==2722 and h.index.is_unique and h.parent.is_unique
    assert (draw.index==draw.parent).all() and not draw.blocked.any()
    assert (x.sep<=3).all() and (x.second>3).all() and not x.prior.any()
    assert not x[['hit_v97','hit_archive','hit_other','hit_protected','hit_earlier','prior_BC','peer','prior','V11_eligible']].any().any()
    assert set(x.parent)<=set(draw.index) and set(h.index)==set(x.index[q.status.isin(['well','sparse'])])
    assert not set(h.columns)&{'truth','dated','registry','class_ok','spectral'}
    assert h.trigger.ge(START).all() and h.trigger.add(90).lt(END).all() and h.timely.all() and h.usable.all()
    assert all(h.fold==[int(digest('fold',p)[:10],16)%5 for p in h.parent])
    assert all(h.assigned==[['ordinary','guard'][int(digest('arm',p)[:10],16)%2] for p in h.parent])
    assert not B.veto(x,pd.read_csv(C/'results/exclusions.csv.gz')).any()
    assert not B.veto(x,pd.read_csv(OLD/'screen_exclusions.csv.gz')).any()
    assert not B.veto(x,B.protected()).any()
    assert B.veto(x,pd.read_csv(R/'exclusions.csv.gz')).all()
    assert len(dload('flow'))==len(draw) and not q.training_allowed.any() and not q.V11_eligible.any()
    assert q.classification_receipt.isna().all() and q.broker_receipt.isna().all()
    assert not q.loc[~q.class_ok,'truth'].notna().any()
    assert (q.loc[q.class_ok,'bound']-q.loc[q.class_ok,'trigger']).between(0,181).all()
    saved=U.read(R/'supported_training.npz')
    assert len(saved['ids'])==66 and not set(saved['ids'])&set(x.index)
    assert set(saved['role'])=={'train'} and not saved['delayed'].any() and sum(saved['truth']=='Ibc')==4
    assert not set(saved['ids'])&set(df(C/'results/holds.csv').index)
    print('Verified eligibility, role and date separation, forecast folds, arm draws and exclusions',flush=True)
def replay():
    h=dload('observations');events=pd.read_csv(R/'timed_events.csv',float_precision='round_trip')
    assert not events.duplicate.any() and events.mjd.lt(END).all() and events.offset_s.abs().dropna().le(2.00001).all()
    assert events.cost.isna().equals(events.evidence.isin(['missing','conflict']))
    by={k:t for k,t in events.groupby('object_id')};w=joblib.load(R/'streams.joblib')
    count=0
    for tag,modes in [('',MODES),('packet_',['ordinary_packet','guard_packet'])]:
        v=U.read(R/(tag+'features.npz'));a=U.read(R/(tag+'calls.npz'));t=pd.read_csv(R/(tag+'schedules.csv'),float_precision='round_trip')
        assert np.array_equal(v['ids'],h.index) and np.array_equal(a['ids'],h.index)
        assert np.array_equal(v['fold'],h.fold) and np.array_equal(a['modes'],modes)
        assert len(t)==len(h)*len(modes)
        ok=t.usable.to_numpy().reshape(len(h),-1).T
        assert not np.any(ok[0]&~ok[1])
        rows=iter(t.itertuples())
        for j,(oid,b) in enumerate(h.iterrows()):
            e,lim=w[oid];g=by[oid];secs=g.cost.to_numpy()
            assert e[0,4]==0 and abs(e[0,0]-b.trigger)<1e-6 and e[-1,0]<=b.trigger+90+1e-6
            assert hashlib.sha256(e.tobytes()).hexdigest()==b.fingerprint
            assert np.all(np.diff(e[:,0])>=0)
            if not tag:
                close(g.mjd,e[:,0]);close(g.band,e[:,1]);close(g.flux,e[:,2])
                assert np.all(lim[:,0]<0) and np.all(lim[:,0]>=-60)
                for band in (0,1):assert np.all(np.diff(e[e[:,1]==band,0])>2/86400)
            for i,m in enumerate(modes):
                r=next(rows);count+=1
                assert r.mode==m and r.object_id==oid
                ix=np.fromstring(r.selected,sep=' ',dtype=int)
                assert ix[0]==0 and (m=='full' or len(ix)<=7) and np.all(np.diff(ix)>0)
                if r.known:close(r.seconds,sum(secs[ix[1:]]))
                if m.endswith('180') and r.scorable:assert r.seconds<=180
                if m.endswith('packet'):assert not e[ix,4].any()
                if m in ('ordinary','guard') or j%17==0:
                    rec,d=Q.replay(e,secs,m,b.MWEBV)
                    for k in ['selected','spent','repeat','precise_repeat','usable','six30','scorable']:assert rec[k]==getattr(r,k)
                    if r.usable and j%79==0:
                        u,z=G.vec(d,lim,b.MWEBV);close(u,v['x'][i,j]);close(z,v['z'][i,j])
            if not tag:
                prefix=(len(e)+1)//2;masked=e.copy();masked[masked[:,4]==1,2]=np.nan
                idx=Q.choose(e,secs,'guard')[0]
                assert np.array_equal(idx,Q.choose(masked,secs,'guard')[0])
                assert np.array_equal(idx[idx<prefix],Q.choose(e[:prefix],secs[:prefix],'guard')[0])
        for k in range(5):
            j=ok&(v['fold'][None,:]==k)
            for pol,scores in G.frozen(k,v['x'][j],v['z'][j]).items():
                close(scores,a[pol][j]);assert np.array_equal(a[pol][:,:,3]>=0,ok)
    print('Verified',count,'schedules, exposure budgets, future masking and frozen predictions',flush=True)
def scores():
    p=U.read(R/'calls.npz');h=dload('observations');q=dload('verified').loc[h.index];y=q.truth.map(B.codes).fillna(-1).values.astype(int)
    scores=pd.read_csv(R/'metrics.csv').set_index(['group','policy','mode'])
    gates=pd.read_csv(R/'gates.csv').set_index(['group','policy','mode','metric'])
    for label,mask in [('sparse',~h.quality),('combined',h.usable),('spectral',q.spectral),('sparse_spectral',~h.quality&q.spectral)]:
        j=(y>=0)&mask.values
        for pol in POLS:
            for m in ['ordinary','guard','full']:
                v=p[pol][MODES.index(m),j]
                a=U.metric(y[j],v)
                for k,val in a.items():close(float(val),float(scores.loc[(label,pol,m),k]))
                for k,ok in U.evaluate(a).items():assert ok==gates.loc[(label,pol,m,k),'passed']
                b=v[:,3]>=0
                close(a['AP'],average_precision_score(y[j][b]==2,v[b,2]))
    assert not scores['passes'].any()
    print('Verified',len(gates),'gate decisions. No promotion',flush=True)
def verification_queue():
    a=dload('verification_queue');b=dload('review_form');w=dload('parent_audit')
    s=json.loads((P/'search_notes.json').read_text())['records']
    assert len(a)==1725 and a.index.is_unique and a.parent.is_unique and len(b)==44 and b.index.is_unique
    assert set(a.index)==set(w.index[(w.status=='sparse') & w['class'].isna()])
    assert set(b.index)==set(a.index[a.prioritization!='other'])
    assert set(a.parent[a.flag])=={t['parent'] for t in s} and len(s)==22
    assert not a.training_allowed.any() and not a.V11_eligible.any()
    assert list(b.dropna(axis=1,how='all'))==['parent','ra','dec','alias_list','trigger']
    z=a.loc[b.index]
    assert z.groupby(['stratum','trigger_month']).flag.mean().eq(.5).all()
    v=pd.read_csv(R/'verified_intervals.csv')
    assert len(v)==12 and v.call_verification_fraction.eq(0).all()
    assert v.loc[v.metric=='FPR','n'].eq(41).all() and v.loc[v.metric=='recall','n'].eq(3).all()
    assert v.loc[v.metric=='precision','upper95'].isna().all()
    d=pd.read_csv(R/'ibc_diagnosis.csv')
    timed=pd.read_csv(R/'schedules.csv').set_index(['object_id','mode'])
    linked=timed.loc[pd.MultiIndex.from_frame(d[['object_id','mode']])]
    assert d.repeated.dtype==bool and len(d)==90
    assert np.array_equal(d['repeated'],linked['repeat']) and np.array_equal(d['selected'],linked['selected'])
    assert len(d[d.assigned])==18 and d.loc[d.assigned,'parent'].nunique()==3
    assert not (d.loc[d['mode']!='full','decision']==2).any()
    print('Verified evidence queue, 22 matched pairs, interval denominators and missing labels',flush=True)
def audit():
    if not __debug__:raise RuntimeError('Enable assertions')
    verification_queue();sources();membership();replay();scores()
if __name__=='__main__':audit()
