"""Replay the fixed eligibility clock. Candidates stay outside all fitting and threshold roles."""
from core_c import *
from fresh_c import jobs
def ingest():
    a=df(R/'external_positions.csv')
    ids=sorted(a.index)
    jobs0=list(jobs(ids));assert int((S/'queries.done').read_text())==len(jobs0)
    data=[[],[]]
    for part,end,q,p in jobs0:
        m=json.loads(p.with_suffix('.json').read_text())
        assert m['sha256']==B.sha(p) and m['query_hash']==hashlib.sha256(q.encode()).hexdigest()
        u=pd.read_csv(p,float_precision='round_trip',dtype={'pid':str,'candid':str})
        assert set(u.oid)<=set(part) and len(u)==m['n'] and u.mjd.lt(end).all() and u.fid.isin([1,2]).all()
        data[int('pid' not in u)].append(u)
    raw,l=[pd.concat(g,ignore_index=True) for g in data]
    b=a.reindex(raw.oid)
    sep=np.hypot(((raw.ra.values-b.ra.values+180)%360-180)*np.cos(np.deg2rad(b.dec.values)),raw.dec.values-b.dec.values)*3600.
    use=(sep<=3)&raw.fid.isin([1,2])&raw.magpsf.between(0,40,inclusive='neither')&raw.sigmapsf.gt(0)&raw.rb.ge(.55)&raw.isdiffpos.isin([-1,1])&~raw.dubious.eq(True)
    x=raw[use].sort_values(['oid','mjd','pid','candid']).drop_duplicates(['oid','fid','pid']).copy()
    delta=x.groupby(['oid','fid']).mjd.diff();x=x[delta.isna()|delta.gt(2/86400)].copy()
    x['band']=x.fid-1;f=10**(.4*(27.5-x.magpsf))
    x['flux']=x.isdiffpos*f;x['err']=.4*np.log(10)*x.sigmapsf*f
    t=x[x.flux>=3*x.err].groupby('oid').mjd.min()
    x['dt']=x.mjd-x.oid.map(t)
    x=x[x.dt.between(0,90)]
    l['dt']=l.mjd-l.oid.map(t)
    s=l[(l.dt>=-60)&(l.dt< -2/86400)&l.diffmaglim.between(15,24)].copy()
    det={k:u.mjd.to_numpy() for k,u in raw.groupby(['oid','fid'])}
    keep=[(o.oid,o.fid) not in det or np.min(abs(det[o.oid,o.fid]-o.mjd))>2/86400 for o in s.itertuples()]
    s=s[keep].copy();s['night']=np.floor(s.mjd);s['band']=s.fid-1;s['flux']=10**(.4*(27.5-s.diffmaglim))
    s=s.sort_values(['oid','night','fid','diffmaglim','mjd']).drop_duplicates(['oid','night','fid'],keep='last')
    ds={k:u[['mjd','band','flux','err']].to_numpy(float) for k,u in x.groupby('oid')}
    ls={k:u[['dt','band','flux']].to_numpy(float) for k,u in s.groupby('oid')}
    a['trigger']=t;a['complete']=a.trigger.add(90).le(60675)
    a['usable']=[k in ds and B.usable(ds[k]) for k in a.index]
    a['reason']=np.select([a.trigger.isna(),~a.complete,~a.usable],['no_trigger','incomplete','insufficient'],default='eligible')
    a['nights']=[len(np.unique(np.floor(ds[k][:,0]))) if k in ds else 0 for k in a.index]
    a['sparse']=[not V.qd(ds[k]) if a.at[k,'reason']=='eligible' else None for k in a.index]
    a['receipt']=np.nan
    dump(a,'external_screen',True)
    sel=a.query("reason=='eligible'")
    observations=[(ds[k],ls.get(k,np.empty((0,3)))) for k in sel.index]
    for (d,l),t in zip(observations,sel.trigger):
        assert d[0,0]==t and d[-1,0]<=t+90 and (l[:,0]<0).all()
    joblib.dump(observations,R/'external.joblib')
    print(a.reason.value_counts().to_dict(),sel['sparse'].value_counts().to_dict())
def data():
    h=records();a=df(R/'external_screen.csv').query("reason=='eligible'")
    assert not h.index.intersection(a.index).size
    c=joblib.load(U/'curves.joblib')[:N];l=joblib.load(U/'limits.joblib')[:N]
    samples=list(zip(c,l))+joblib.load(R/'external.joblib')
    assert len(samples)==N+len(a)
    return h,a,samples,np.r_[h.MWEBV,a.MWEBV]
if __name__=='__main__':verify();ingest()
