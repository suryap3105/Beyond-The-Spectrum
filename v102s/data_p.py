"""Replay the two admitted development sources and earlier archive using exactly the locked rows."""
from common_p import *
from broker_s import load_raw
import limits_p as taps
def new_curves():
    meta=df(A/'outside_screen.csv').query("keep").copy()
    stored=df(A/'screen.csv.gz')
    prior=stored.loc[df(A/'review_queue.csv').query("reason=='prior_record'").index]
    assert not set(meta.index)&set(stored.index)
    a,ids=load_raw();xy=pd.concat([meta[['ra','dec']],prior[['ra','dec']]])
    assert sorted(xy.index)==sorted(ids)
    b=xy.reindex(a.oid)
    sep=np.hypot(((a.ra.values-b.ra.values+180)%360-180)*np.cos(np.deg2rad(b.dec.values)),a.dec.values-b.dec.values)*3600.
    use=(sep<=3)&a.fid.isin([1,2])&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&a.rb.ge(.55)&a.isdiffpos.isin([-1,1])&~a.dubious.eq(True)
    a=a[use].sort_values(['oid','mjd','pid','candid']).drop_duplicates(['oid','fid','pid']).copy()
    delta=a.groupby(['oid','fid']).mjd.diff();a=a[delta.isna()|delta.gt(2/86400)].copy()
    a['band']=a.fid-1;flux=10**(.4*(27.5-a.magpsf))
    a['flux']=a.isdiffpos*flux;a['err']=.4*np.log(10)*a.sigmapsf*flux
    trigger=a[(a.flux/a.err)>=3].drop_duplicates('oid').set_index('oid')
    prior=prior[['parent','trigger','history_start','spec_obs','spec_record','bound']].copy()
    prior['earliest_clean_tap']=trigger.mjd
    prior['earlier_than_record']=prior.earliest_clean_tap<prior[['spec_record','bound']].min(axis=1)
    prior['receipt_verified']=False
    t=trigger.mjd.reindex(a.oid).values
    a=a[(a.mjd.values>=t)&(a.mjd.values<=t+90)]
    curves={};rows=[]
    for oid,u in a[a.oid.isin(meta.index)].groupby('oid'):
        d=u[['mjd','band','flux','err']].to_numpy(float)
        curves[oid]=d
    return curves
def collect():
    C.verify(A/'joint_seal.json')
    h,z=cohort()
    raw=joblib.load(A/'stream.joblib')
    u=new_curves()
    past=joblib.load(D/'results/observations.joblib')[-len(z):]
    curves=[raw[k] for k in h.index[:MAIN]]+[u[k] for k in h.index[MAIN:]]+[v[0] for v in past]
    trig=np.r_[h.trigger,[v[4] for v in past]]
    end=np.r_[h.trigger+90,[v[5] for v in past]]
    idx=h.index.append(z.index)
    dust=np.r_[h.MWEBV,z.MWEBV]
    with np.load(A/'joint_gr.npz') as g,np.load(D/'results/main.npz') as j:
        assert np.array_equal(idx,np.r_[g['ids'],j['ids'][-len(z):]])
        gr=np.vstack([g['gr'],j['gr'][-len(z):]])
        ok=np.r_[np.ones(N,bool),j['ok'][-len(z):]]
    print(len(curves),ok.sum(),np.isfinite(trig).sum(),gr.dtype,flush=True)
    for i,d in enumerate(curves):
        if len(d):
            assert np.isfinite(d).all() and (d[:,3]>0).all() and np.isin(d[:,1],[0,1]).all()
            assert (i==N+890 or d[:,0].min()>=trig[i]-1e-7) and d[:,0].max()<=min(end[i],trig[i]+90)+1e-7 and d[:,0].max()<(60675 if i<N else 61375),(i,d[[0,-1],0],trig[i],end[i])
        assert B.usable(d)==ok[i],(i,d.shape)
        if ok[i]:
            assert np.allclose(B.summarize(d,dust[i]),gr[i],equal_nan=True,rtol=1.e-6,atol=1.e-6),(i,idx[i])
            if i<N:assert bool(V.qd(d))==h.quality.iat[i]
    cropped=[d[d[:,0]>=t-1e-7] for d,t in zip(curves,trig)]
    changed=[i for i,(d,c) in enumerate(zip(curves,cropped)) if len(d)!=len(c)]
    assert changed==[N+890]
    for i in changed:
        assert B.usable(cropped[i])==ok[i]
        gr[i]=B.summarize(cropped[i],dust[i])
    print('Removed historic pre-trigger visits',changed)
    curves=cropped
    np.savez_compressed(R/'base.npz',ids=idx.to_numpy(str),gr=gr,ok=ok,trig=trig,end=end,dust=dust)
    joblib.dump(curves,R/'curves.joblib')
    print('Day-90 replay verified',len(idx),sum(ok[N:]),flush=True)
def history():
    p=np.load(R/'base.npz')
    rows=taps.roster()
    assert np.array_equal(rows.index,p['ids']) and (S/'tap.done').exists()
    a=[];d=[]
    for ids,end,q,f in taps.jobs(rows):
        m=json.loads(f.with_suffix('.json').read_text())
        assert m['sha256']==B.sha(f) and m['ids']==ids and m['end']==end and m['query_hash']==hashlib.sha256(q.encode()).hexdigest()
        b=pd.read_csv(f,float_precision='round_trip')
        assert len(b)==m['n'] and set(b.oid)<=set(ids) and b.fid.isin([1,2]).all() and b.mjd.lt(end).all()
        (a if 'diffmaglim' in b else d).append(b)
    a=pd.concat(a,ignore_index=True);d=pd.concat(d,ignore_index=True)
    a['i']=rows.index.get_indexer(a.oid)
    a['dt']=a.mjd-p['trig'][a.i]
    s=a[(a.dt>=-60)&(a.dt< -2/86400)&a.diffmaglim.between(15,24)].copy()
    s['night']=np.floor(s.mjd)
    det={k:np.sort(g.mjd.values) for k,g in d.groupby(['oid','fid'])}
    def distinct(x):
        v=det.get((x.oid,x.fid))
        return v is None or np.min(abs(v-x.mjd))>2/86400
    unique=s[[distinct(x) for x in s.itertuples()]].copy()
    distinct_visits=unique.sort_values(['i','night','fid','diffmaglim','mjd']).drop_duplicates(['i','night','fid'],keep='last')
    v=distinct_visits.copy()
    v['band']=v.fid-1;v['flux']=10**(.4*(27.5-v.diffmaglim))
    out=[np.empty((0,3)) for _ in rows.index]
    for i,g in v.groupby('i'):out[i]=g[['dt','band','flux']].to_numpy(float)
    v.to_csv(R/'pretrigger.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('raw limits, window, independent, nightly, parents',len(a),len(s),len(unique),len(v),sum(len(t)>0 for t in out))
    joblib.dump(out,R/'limits.joblib')
if __name__=='__main__':
    if 'limits' not in sys.argv:collect()
    if 'replay' not in sys.argv:history()
