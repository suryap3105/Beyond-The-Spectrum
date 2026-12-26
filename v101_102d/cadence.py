"""Historical exposure replay. Preserve original support, provenance, sign, limits and independent/reference errors."""
from survey import *
from alerts import tables,jobs
import joblib
sys.path.insert(0,str(PRE))
import train as T
from train import B,C,V
from v99_photometry import reference_visits,tap_visits
def read_all(h):
    assert (S/'tap.done').exists()
    parts={t:[] for t in tables}
    for ids,end,q,path in jobs(h):
        m=json.loads(path.with_suffix('.json').read_text())
        assert m['ids']==ids and m['end']==end and m['query_hash']==hashlib.sha256(q.encode()).hexdigest() and B.sha(path)==m['sha256']
        table=q.split('ztf.')[1].split(' ')[0]
        t=pd.read_csv(path,dtype={'parent_candid':str,'candid':str},float_precision='round_trip')
        assert len(t)==m['n'] and t.mjd.lt(end).all() and set(t.oid)<=set(ids)
        if len(t):
            for c in t:
                if c in ('dubious','has_stamp'):
                    t[c]=t[c].astype(str).str.lower().map({'true':True,'false':False})
                elif c not in ('candid','parent_candid','oid'):
                    t[c]=pd.to_numeric(t[c],errors='coerce')
            parts[table].append(t)
    data={t:pd.concat(v,ignore_index=True) for t,v in parts.items()}
    for t,v in data.items():print(t,len(v),v.oid.nunique(),flush=True)
    return data
def novel(v,d):
    if not len(d) or not len(v):return np.ones(len(v),bool)
    return ~(((np.abs(v[:,None,0]-d[None,:,0])<=2/86400)&(v[:,None,1]==d[None,:,1])).any(1))
def unique(v):
    if not len(v):return v
    v=v[np.argsort(v[:,0],kind='stable')]
    use=np.ones(len(v),bool)
    for b in [0,1]:
        j=np.flatnonzero(v[:,1]==b)
        use[j[1:][np.diff(v[j,0])<=2/86400]]=False
    return v[use]
def group(data,x):
    u=data['non_detection']
    n=u[u.diffmaglim.between(15,24)].copy()
    n['band']=n.fid-1
    a=data['detection']
    sep=np.hypot(((a.ra.to_numpy()-x.ra.reindex(a.oid).values+180)%360-180)*np.cos(np.deg2rad(x.dec.reindex(a.oid).values)),a.dec.to_numpy()-x.dec.reindex(a.oid).values)*3600
    b=a[(sep<=3)&a.rb.ge(.55)&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&a.isdiffpos.isin([-1,1])&~a.dubious.eq(True)].copy()
    amp=10**(.4*(27.5-b.magpsf))
    b['flux']=amp*b.isdiffpos;b['error']=amp*b.sigmapsf*np.log(10)*.4;b['band']=b.fid-1
    f=tap_visits(data['forced_photometry'],x)
    f=f[np.isfinite(f[['flux','error','mjd']]).all(axis=1)&f.error.gt(0)&f.rfid.notna()].copy()
    defs=lambda g,cols:{oid:d[cols].to_numpy(float) for oid,d in g.groupby('oid')}
    return (defs(n,['mjd','band','diffmaglim']),defs(b,['mjd','band','flux','error']),
        {oid:d for oid,d in f.groupby('oid')},defs(a.assign(band=a.fid-1),['mjd','band']))
def prepare():
    R.mkdir(exist_ok=True)
    x=target()
    h=T.read()
    print("Reading exposures",flush=True)
    data=read_all(x)
    nd,det,force,all_det=group(data,x)
    raw={name:d.groupby("oid").size().to_dict() for name,d in data.items()}
    origin=joblib.load(B.V/'inputs/visits.joblib')
    old=dict(zip(h.index,joblib.load(PRE/'results/curves.joblib')))
    curves=[];summary=[];trace=[]
    for oid,r in x.iterrows():
        dev=r.cohort=='development'
        d=old[oid] if dev else origin[oid][0]
        orig_f=origin[oid][1] if oid in origin else np.empty((0,6))
        s=d[d[:,2]/d[:,3]>=3,0]
        first=s.min() if len(s) else np.nan
        stop=min(first+90,60675. if dev else np.nextafter(61375.,0)) if np.isfinite(first) else np.nan
        if dev:assert np.isclose(stop,h.loc[oid,'asof'],rtol=0,atol=1.e-8)
        assert r.usable==B.usable(d)
        d=d[d[:,0]<=stop]
        def within(v):return unique(v[(v[:,0]>=first-60)&(v[:,0]<=stop)])
        a=within(det.get(oid,np.empty((0,4))))
        added=a[novel(a,d)]
        base=np.vstack([d,added])
        f=np.empty((0,6))
        if oid in force and np.isfinite(first):
            g=force[oid]
            f=unique(reference_visits(g[g.mjd.between(first-60,stop)],d))
            f=f[novel(f,base)]
        old_overlap=sum(~novel(f,orig_f))
        lim=within(nd.get(oid,np.empty((0,3))))
        lim=lim[novel(lim,base)&novel(lim,f)&novel(lim,all_det.get(oid,np.empty((0,2))))]
        assert all((a[:,0]<=stop).all() and np.isfinite(a).all() for a in (d,added,f,lim))
        for src,arr in [('detection',added),('forced',f),('limit',lim)]:
            for v in arr:
                trace.append(dict(object_id=oid,channel=src,mjd=v[0],band=int(v[1]),flux=v[2] if len(v)>3 else np.nan,
                    independent_error=v[3] if len(v)>3 else np.nan,reference=v[4] if len(v)>4 else np.nan,
                    shared_error=v[5] if len(v)>4 else np.nan,limit_mag=v[2] if len(v)==3 else np.nan,receipt_mjd=np.nan))
        union=np.vstack([base,f[:,:4]])
        if len(f):union[-len(f):,3]=np.hypot(f[:,3],f[:,5])
        curves.append((d,added,f,lim,first,stop))
        summary.append(dict(object_id=oid,cohort=r.cohort,sparse=not r.Q_D,trigger=first,stop=stop,base=len(d),ok=B.usable(d),
          new_detection=len(added),forced=len(f),force_previously_cached=old_overlap,new_forced=len(f)-old_overlap,
          negative_forced=sum(f[:,2]<0),limits=len(lim),pre_limits=sum(lim[:,0]<first),post_limits=sum(lim[:,0]>=first),
          nights=len(np.unique(np.floor(d[:,0]))),union_nights=len(np.unique(np.floor(union[:,0]))),
          union_ok=B.usable(union),**{'raw_'+t:m.get(oid,0) for t,m in raw.items()}))
    z=pd.DataFrame(summary).set_index('object_id')
    assert np.array_equal(z.ok.values[:sum(h.clean)],T.load("day90")['ok'][h.clean])
    z.to_csv(R/'acquisition.csv')
    pd.DataFrame(trace).to_csv(R/'supplement.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    joblib.dump(curves,R/'observations.joblib',compress=1)
    print(z.groupby(['cohort','sparse'])[['base','ok','new_detection','forced','new_forced','negative_forced','limits','union_ok']].sum().to_string())
    (R/'cadence.done').write_text(str(len(curves)))
if __name__=='__main__':prepare()
