"""Build as-of observation streams. Archive-only forced photometry is hidden during scheduling."""
from registry_c import *
import measure_b as MB
def keymatch(d,t,b,tol=2.):
    if not len(d):return None
    dt=np.where(d[:,1]==b,np.abs(d[:,0]-t),1.e6)
    i=int(np.argmin(dt))
    return i if dt[i]<=tol/86400 else None
def fink():
    rows=[]
    for f in sorted((S/'alerts').glob('b*.gz')):rows.extend(json.loads(gzip.decompress(f.read_bytes())))
    a=pd.DataFrame(rows).rename(columns=lambda v:v[2:])
    for k in ['jd','fid','exptime','field','ra','dec','magpsf','sigmapsf','drb','rb','nbad','fwhm','diffmaglim']:
        a[k]=pd.to_numeric(a[k],errors='coerce')
    a['mjd']=a.jd-2400000.5;a['band']=a.fid-1
    assert a.mjd.lt(END).all() and a.band.isin([0,1]).all()
    return a.sort_values('mjd',kind='stable')
def build():
    h,u=cohort();curves=joblib.load(OLD/'histories.joblib');aux=joblib.load(OLD/'new.joblib')
    extra=df(A/'results/original_added.csv')
    forced={k:v[['mjd','band']].to_numpy() for k,v in extra[extra.kind.eq('forced')].groupby(level=0)}
    # Do not allow a rejected detection to become a second censored opportunity.
    def byid(files):
        v=pd.concat([pd.read_csv(p,usecols=['oid','fid','mjd','diffmaglim']) for p in files],ignore_index=True)
        v['band']=v.fid-1
        return {k:z[['mjd','band','diffmaglim']].to_numpy() for k,z in v.groupby('oid')}
    oldraw=byid(list((PRE/'sources/depth').glob('coverage_detection*.csv.gz')))
    newraw=byid([f for q in ['tap','more'] for f in (PRE/'sources'/q).glob('parents_detection*.csv.gz')])
    nondet=byid([f for q in ['tap','more'] for f in (PRE/'sources'/q).glob('parents_non_detection*.csv.gz')])
    assert len(oldraw)==1493 and len(nondet)>600
    a=fink();by={k:q for k,q in a.groupby('objectId')}
    limits=joblib.load(U.U/'limits.joblib');base=F.history()
    pos={k:i for i,k in enumerate(base.index)};info=[];data={};records=[]
    for rowset,frame in [('historical',h),('additional',u)]:
        for oid,v in frame.iterrows():
            if rowset=='historical':
                orig=curves[oid]['events'];s=forced.get(oid,[])
                late=[keymatch(s,t,b)!=None for t,b in orig[:,:2]]
                lim=limits[pos[oid]];raw=oldraw[oid]
                pop='original'
            else:
                orig=aux[oid]['full'];lim=aux[oid]['limits']
                late=[keymatch(aux[oid]['base'],t,b)==None for t,b in orig[:,:2]]
                raw=newraw[oid]
                pop='unresolved' if v.status=='unconfirmed' else ('delayed' if v.delayed else 'primary')
            items=[[*r,bool(l),'forced' if l else ('base' if np.isfinite(r[2]) else 'limit'),np.nan,np.nan] for r,l in zip(orig,late)]
            def locate(t,b):return keymatch(np.array([q[:2] for q in items]),t,b)
            if rowset=='additional':
                for t,b,mag in nondet.get(oid,[]):
                    if v.trigger<t<=v.trigger+90 and 15<=mag<=24 and keymatch(raw,t,b) is None and locate(t,b) is None:
                        items.append([t,b,np.nan,mag,False,'limit',np.nan,np.nan])
            for r in by.get(oid,[]).itertuples() if oid in by else []:
                t=r.mjd;b=int(r.band)
                if not v.trigger-1.e-7<=t<=v.trigger+90:continue
                i=locate(t,b);valid=r.tag=='valid'
                if i is not None and valid:
                    items[i][6]=r.exptime;items[i][7]=r.field
                if i is not None and np.isfinite(items[i][2]):continue
                if valid and r.isdiffpos in ('t','1',1) and r.rb>=.55 and r.drb>=.9 and r.nbad==0 and .3<=r.fwhm<=4 and 0<r.magpsf<40 and r.sigmapsf>0:
                    sep=3600*np.hypot(((r.ra-v.ra+180)%360-180)*np.cos(np.deg2rad(v.dec)),r.dec-v.dec)
                    flux=10**(.4*(27.5-r.magpsf));err=flux*.4*np.log(10)*r.sigmapsf
                    if sep<=1.5 and flux>=5*err and keymatch(raw,t,b) is None and t>v.trigger:
                        item=[t,b,flux,err,False,'new_detection',r.exptime,r.field]
                        if i is None:items.append(item)
                        else:items[i]=item
                        continue
                if i is None and t>v.trigger and 15<=r.diffmaglim<=24:
                    # Other recorded visits consume budget even if no reliable flux was returned.
                    items.append([t,b,np.nan,r.diffmaglim,False,'new_limit' if r.tag=='upperlim' else 'failed',r.exptime,r.field])
            # A rejected ALeRCE packet still establishes a visit, even when absent from Fink.
            for t,b,mag in raw:
                if b in (0,1) and v.trigger<t<=v.trigger+90 and locate(t,b) is None:
                    items.append([t,b,np.nan,mag,False,'failed_alerce',np.nan,np.nan])
            items.sort(key=lambda p:p[0])
            e=np.array([q[:5] for q in items],float)
            assert np.isfinite(e[0,2]) and abs(e[0,0]-v.trigger)<1.e-6 and e[-1,0]<=v.trigger+90+1.e-6
            for i,q in enumerate(items):records.append([oid,i,*q])
            data[oid]=(e,lim)
            info.append(dict(object_id=oid,population=pop,role='original' if pop=='original' else v.role,MWEBV=v.MWEBV,year=v.year,
                source=v.source if pop=='original' else v.cohort,trigger=v.trigger,fold=v.fold if pop=='original' else -1,
                fingerprint=hashlib.sha256(e.tobytes()).hexdigest(),n=len(e),forced=sum(e[:,4]==1),limits=sum(~np.isfinite(e[:,2])),
                extra_det=sum(k[5]=='new_detection' for k in items),extra_limits=sum(k[5]=='new_limit' for k in items),
                failed=sum(k[5].startswith('failed') for k in items)))
    h=pd.DataFrame(info).set_index('object_id')
    h.to_csv(R/'streams.csv')
    events=pd.DataFrame(records,columns=['object_id','index','mjd','band','flux','error_or_limit_mag','delayed','origin','seconds_fink','field_fink'])
    events.to_csv(R/'events.csv',index=False);joblib.dump(data,R/'streams.joblib',compress=1)
    print(h.groupby('population')[['n','forced','limits','extra_det','extra_limits','failed']].sum(),flush=True)
if __name__=='__main__':build()
