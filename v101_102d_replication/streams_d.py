"""Reproduce C exposure eligibility and prevent late or rejected observations from becoming free visits."""
from common_d import *
from streams_c import keymatch
def fink():
    rows=[]
    for f in sorted((S/'alerts').glob('b*.gz')):rows.extend(json.loads(gzip.decompress(f.read_bytes())))
    a=pd.DataFrame(rows).rename(columns=lambda v:v[2:])
    for k in ['jd','fid','exptime','field','ra','dec','magpsf','sigmapsf','drb','rb','nbad','fwhm','diffmaglim']:
        a[k]=pd.to_numeric(a[k],errors='coerce')
    a['mjd']=a.jd-2400000.5;a['band']=a.fid-1
    assert a.mjd.lt(END).all() and a.band.isin([0,1]).all()
    return a.sort_values('mjd',kind='stable')

def data():
    def table(label):
        fs=sorted((S/'tap').glob('parents_'+label+'_*.csv.gz'))
        return pd.concat([pd.read_csv(f,dtype={'pid':str,'candid':str,'parent_candid':str}) for f in fs],ignore_index=True)
    return {k:table(k) for k in F.COLS}
def build():
    check('photometry');check('linkage')
    x=dload('requests').drop(columns=['old','conflict','admitted','unusable','reason','complete_followup','early_record','bound']);a=data()
    for label,rows in a.items():assert rows.mjd.lt(END).all() and set(rows.oid)<=set(x.index)
    t,d,f=V.catalogue(x,a);lim=V.limits(a,t)
    d={k:V.matrix(v) for k,v in d.groupby('oid')};f={k:V.matrix(v) for k,v in f.groupby('oid')}
    def rawby(z):
        return {k:w[['mjd','band','diffmaglim']].to_numpy() for k,w in z.assign(band=z.fid-1).groupby('oid')}
    dd=rawby(a['detection']);nondet=rawby(a['non_detection'])
    by={k:v for k,v in fink().groupby('objectId')}
    x['trigger']=t;x['timely']=(x.trigger-x.discovery).between(-60,60)
    x['usable']=[k in d and B.usable(d[k]) for k in x.index]
    x['quality']=[bool(K.V.qd(d[k])) if k in d and B.usable(d[k]) else False for k in x.index]
    x['status']=np.select([x.trigger.isna(),x.trigger.lt(START),x.trigger.add(90).ge(END),~x.timely,~x.usable,x.quality],
                       ['no_trigger','old_trigger','censored','date_review','few_nights','well'],default='sparse')
    x['broker_receipt']=np.nan;x['training_allowed']=False
    events=[];streams={};stats=[]
    save(x,'disposition')
    print('Disposition',x.status.value_counts().to_dict(),flush=True)
    for oid,v in x[x.status.isin(['well','sparse'])].iterrows():
        base=d[oid];raw=dd[oid];forced=V.unique(base,f.get(oid,np.empty((0,4))))
        orig=V.merge(base,forced);late=[keymatch(base,t,b) is None for t,b in orig[:,:2]]
        items=[[*r,bool(l),'forced' if l else ('base' if np.isfinite(r[2]) else 'limit'),np.nan,np.nan] for r,l in zip(orig,late)]
        def locate(t,b):return keymatch(np.array([q[:2] for q in items]),t,b)
        if oid in nondet:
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
        assert e[0,4]==0 and B.usable(e[:,:4])
        for i,q in enumerate(items):events.append([oid,i,*q])
        limits=lim.get(oid,np.empty((0,3)))
        streams[oid]=(e,limits)
        stats.append(dict(object_id=oid,n=len(e),failed=sum(q[5].startswith('failed') for q in items),extra=sum(q[5]=='new_detection' for q in items),
             forced=int(sum(e[:,4])),nondetections=sum(q[5].endswith('limit') for q in items),base=len(base),fingerprint=hashlib.sha256(e.tobytes()).hexdigest()))
    h=pd.DataFrame(stats).set_index('object_id').join(x)
    save(h,'observations')
    joblib.dump(streams,R/'streams.joblib',compress=1)
    pd.DataFrame(events,columns=['object_id','index','mjd','band','flux','error_or_limit_mag','delayed','origin','seconds_fink','field_fink']).to_csv(R/'events.csv',index=False)
    print(h.groupby('status')[['n','failed','forced','extra','nondetections','base']].sum())
if __name__=='__main__':build()
