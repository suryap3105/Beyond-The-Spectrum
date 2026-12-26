"""Use recorded exposures only. Reject duplicate times, future packets and missing processing metadata."""
from admit_a import *
from measure_c import pack,pairs
import joblib
def good_position(x,h):
    coords=h.reindex(x.oid)
    target=B.sky(coords)
    delta=np.linalg.norm(B.sky(x)-target,axis=1)*206264.806
    if 'ref_ra' in h:
        ref=coords.assign(ra=coords.ref_ra,dec=coords.ref_dec)
        delta=np.maximum(delta,np.linalg.norm(B.sky(x)-B.sky(ref),axis=1)*206264.806)
    return delta<=3
def format_flux(a,forced):
    key='mag' if forced else 'magpsf';sig='e_mag' if forced else 'sigmapsf'
    x=a.copy()
    for c in [key,sig,'isdiffpos','fid']:x[c]=pd.to_numeric(x[c],errors='coerce')
    ok=x[key].between(0,40,inclusive='neither')&x[sig].gt(0)&x.isdiffpos.isin([-1,1])&x.dubious.eq(False)
    if forced:ok&=x.procstatus.eq(0)&x.sciinpseeing.between(.1,5)
    else:ok&=x.rb.ge(.55)
    x=x[ok].sort_values(['oid','mjd','pid']).drop_duplicates(['oid','fid','pid']).copy()
    delta=x.groupby(['oid','fid']).mjd.diff()
    x=x[delta.isna()|delta.gt(2/86400)].copy()
    a=10**(.4*(27.5-x[key]));x['flux']=x.isdiffpos*a;x['err']=.4*np.log(10)*x[sig]*a
    x['band']=x.fid-1
    return x
def matrix(x):return x[['mjd','band','flux','err']].to_numpy(float)
def between(x,trigger):
    dt=x.mjd-x.oid.map(trigger)
    return x[dt.between(-1.e-7,90)].copy()
def catalogue(h,frames,old=False):
    raw=frames['detection'];f=frames['forced_photometry']
    x=format_flux(raw[good_position(raw,h)],False)
    t=h.trigger if old else x[x.flux>=3*x.err].groupby('oid').mjd.min()
    det=between(x,t)
    f=f[good_position(f,h)].copy()
    f=between(format_flux(f,True),t)
    link=raw.drop_duplicates(['oid','candid']).set_index(['oid','candid']).mjd
    f['packet']=link.reindex(pd.MultiIndex.from_arrays([f.oid,f.parent_candid])).values
    f=f[(f.packet>=f.mjd-2./86400)&(f.packet<=f.oid.map(t)+90)].copy()
    return t,det,f
def limits(frames,trigger):
    s=frames['non_detection'].copy();s['dt']=s.mjd-s.oid.map(trigger)
    s=s[s.dt.between(-60,-2/86400)&s.diffmaglim.between(15,24)].copy()
    known={k:w.mjd.to_numpy() for k,w in frames['detection'].groupby(['oid','fid'])}
    s=s.loc[[(a.oid,a.fid) not in known or min(abs(known[a.oid,a.fid]-a.mjd))>2./86400 for a in s.itertuples()]].copy()
    s['night']=np.floor(s.mjd);s['band']=s.fid-1;s['flux']=10**(.4*(27.5-s.diffmaglim))
    s=s.sort_values(['oid','night','fid','diffmaglim','mjd']).drop_duplicates(['oid','night','fid'],keep='last')
    return {k:u[['dt','band','flux']].to_numpy(float) for k,u in s.groupby('oid')}
def unique(d,recs):
    if not len(recs):return recs
    # Original records always win. Do not double-count an exposure through a second archive.
    taken=np.any((recs[:,1,None]==d[None,:,1])&(np.abs(recs[:,0,None]-d[None,:,0])<=2/86400),axis=1)
    return recs[~taken]
def merge(d,extra):
    out=np.vstack([d,extra])
    return out[np.argsort(out[:,0],kind='stable')]
def extend(h,ds,det,f,label):
    D={k:matrix(g) for k,g in det.groupby('oid')};F={k:matrix(g) for k,g in f.groupby('oid')}
    rows=[];out={};empty=np.empty((0,4));acquired=[]
    for oid,d in ds.items():
        e=h.at[oid,'MWEBV'];start=h.at[oid,'trigger']
        new=unique(d,D.get(oid,empty))
        union=merge(d,new)
        forced=unique(union,F.get(oid,empty))
        obs=merge(union,forced)
        assert abs(obs[0,0]-start)<1.e-6 and obs[-1,0]<=start+90+1e-7 and np.isfinite(obs).all() and (obs[:,3]>0).all()
        for name,u in [('det',new),('forced',forced)]:
            acquired.extend([(oid,name,*v) for v in u])
        out[oid]=dict(base=d,det=union,full=obs)
        def n(a):return len(pairs(a,e))
        def rep(a):
            c=pairs(a,e);return len(c)>1 and np.ptp(c[:,0])>=5
        rows.append(dict(object_id=oid,original=len(d),new_det=len(new),new_forced=len(forced),new_forced_3sigma=sum(forced[:,2]>=3*forced[:,3]),
            n0=n(d),nd=n(union),n1=n(obs),repeat0=rep(d),repeat1=rep(obs),well0=K.V.qd(d),well1=K.V.qd(obs)))
    log=pd.DataFrame(rows).set_index('object_id')
    log.to_csv(R/(label+'_visits.csv'))
    pd.DataFrame(acquired,columns=['object_id','kind','mjd','band','flux','sigma']).to_csv(R/(label+'_added.csv'),index=False)
    print(label,len(h),'extra detections',log.new_det.sum(),'forced',log.new_forced.sum(),'changed',sum(log.new_det+log.new_forced>0),
          'new pair',sum(log.n0.eq(0)&log.n1.gt(0)),'new repeat',sum(~log.repeat0&log.repeat1),flush=True)
    return out
def initial():
    h=history();obs=joblib.load(U.U/'curves.joblib')[:U.N]
    rows={oid:obs[i] for i,oid in enumerate(h.index) if not h.quality.iloc[i]}
    h=h[~h.quality].copy()
    _,d,f=catalogue(h,sparse(),True)
    print('Eligible',len(d),len(f),flush=True)
    x=extend(h,rows,d,f,'original')
    joblib.dump(x,R/'original.joblib',compress=1)
def added():
    c=df(R/'counterparts.csv').query("status=='fetch'").copy();pos=df(R/'request.csv')
    assert pos.index.equals(c.index)
    frames=incoming(False)
    t,d,f=catalogue(pos,frames);c['trigger']=t;c['MWEBV']=pos.MWEBV
    ds={k:matrix(a) for k,a in d.groupby('oid')}
    c['usable']=[k in ds and B.usable(ds[k]) for k in c.index]
    c['quality']=[K.V.qd(ds[k]) if k in ds else False for k in c.index]
    c['sparse']=~c.quality&c.usable
    c['lag_spec']=c.observed-c.trigger
    c['first_alert_receipt_mjd']=np.nan;c['classification_receipt_mjd']=np.nan
    c['year']=pd.to_datetime(c.trigger,origin='1858-11-17',unit='D').dt.year
    c['admission']=np.select([c.trigger.isna(),~c.usable,~c.MWEBV.between(0,4),c.trigger>c.created,~c.lag_spec.between(0,180),c.trigger+90>60675],
          ['no_trigger','insufficient','dust','prior_record','spectrum_time','censored'],default='eligible')
    c.to_csv(R/'admission.csv');print(pd.crosstab(c.admission,c.truth),flush=True)
    a=c[c.admission=='eligible'].copy()
    print(pd.crosstab(a.quality,a.truth),flush=True)
    assert len(a)>0 and a.index.is_unique and a.parent.is_unique
    a.to_csv(R/'new_parents.csv')
    z=extend(a,{k:ds[k] for k in a.index},d,f,'new')
    upper=limits(frames,t)
    joblib.dump(dict(visits=z,limits={k:upper.get(k,np.empty((0,3))) for k in a.index}),R/'new.joblib',compress=1)
if __name__=='__main__':
    if 'initial' in sys.argv:initial()
    if 'added' in sys.argv:added()
