"""Build independent, typed-blind light curves. No peak dates or spectroscopic features."""
from auto_data import *
from extend_photometry import detections
from cohorts import clip

def build():
    p=pd.read_csv(OUT/'pool.csv',index_col='parent',float_precision='round_trip')
    rows=[]
    requested=[]
    for path in sorted((OUT/'alert').glob('*.csv.gz')):
        meta=json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()==meta['sha']
        a=pd.read_csv(path,low_memory=False)
        assert len(a)==meta['rows'] and set(a['i:objectId'])<=set(meta['ids'])
        rows.append(a)
        requested+=meta['ids']
    unavailable=json.loads((OUT/'unavailable.json').read_text())
    assert sorted(requested+unavailable)==sorted(p.oid)
    t=pd.concat(rows,ignore_index=True)
    t.columns=[k.split(':')[-1] for k in t]
    t=t.rename(columns={'objectId':'oid'})
    t['mjd']=t.jd-2400000.5
    t=t[t.fid.isin([1,2])&t.mjd.between(60250,60766)]
    valid=t[t.tag.eq('valid')]
    raw=detections(valid)
    fallback=[]
    if (OUT/'fallback.parquet').exists():
        table=pd.read_parquet(OUT/'fallback.parquet')
        if len(table):fallback.append(table)
    for path in sorted((OUT/'rest').glob('*.json')):
        rows=json.loads(path.read_text())
        if rows:fallback.append(pd.DataFrame(rows))
    if fallback:
        supplement=detections(pd.concat(fallback,ignore_index=True))
        assert not (set(supplement)&set(raw))
        raw.update(supplement)
    report={}
    c={}
    for k,oid in p.oid.items():
        failed=oid in unavailable and not (OUT/'rest'/f'{oid}.json').exists()
        report[k]='broker_error' if failed else 'no_good_detection'
        if oid not in raw:continue
        a=raw[oid]
        a=a[np.lexsort((a[:,3],a[:,0],a[:,1]))]
        a=a[np.r_[True,(np.diff(a[:,1])!=0)|(np.diff(a[:,0])>2/86400)]]
        v=clip(a)
        if v is None:continue
        if not 60310<=v[0,0]<60676:
            report[k]='trigger_outside_2024'
            continue
        report[k]='eligible'
        c[k]=v
    p['status']=pd.Series(report)
    print(p.status.value_counts(),flush=True)
    p.to_csv(OUT/'selection.csv')
    p=p.loc[list(c)].copy()
    p['start']=[a[0,0] for a in c.values()]
    p['n']=[len(a) for a in c.values()]
    m=p.reset_index().set_index('oid')
    t['dt']=t.mjd-t.oid.map(m.start)
    t=t[t.dt.between(-60,90)].copy()
    t['parent']=t.oid.map(m.parent)
    valid=t[t.tag.eq('valid')]
    dates={(k,b):v.dt.to_numpy() for (k,b),v in valid.groupby(['parent','fid'])}
    upper=t[t.tag.eq('upperlim')&t.dt.lt(-2/86400)&t.diffmaglim.between(15,24)].copy()
    upper['night']=np.floor(upper.mjd)
    upper=upper.sort_values('diffmaglim').drop_duplicates(['parent','night','fid'],keep='last')
    upper['flux']=10**(.4*(27.5-upper.diffmaglim))
    u={}
    for k,g in upper.groupby('parent'):
        vals=[[v.dt,v.fid-1,v.flux,v.flux/5] for v in g.itertuples()
              if not (np.abs(dates.get((k,v.fid),np.array([]))-v.dt)<=2/86400).any()]
        if vals:u[k]=np.asarray(vals)
    a=valid[valid.distpsnr1.between(0,5)].copy()
    for name in ['sgmag1','srmag1','simag1','szmag1','magnr']:
        a[name]=a[name].where(a[name].between(11,25))
    for name in ['distpsnr2','distnr']:a[name]=a[name].where(a[name].between(0,40))
    a=a.groupby('parent').median(numeric_only=True).reindex(p.index)
    h=pd.DataFrame(index=p.index)
    use=a.sgscore1.between(0,.7)&a.distpsnr1.le(3.5)
    for key,ext in [('g',p.ext0),('r',p.ext1),('i',.75*p.ext1)]:
        h[key]=a['s'+key+'mag1'].where(use)-ext
    h['offset']=a.distpsnr1.where(use)
    h['gr']=h.g-h.r
    h['ri']=h.r-h.i
    h['gi']=h.g-h.i
    h['iz']=h.i-a.szmag1.where(use)+.55*p.ext1
    h['star']=a.sgscore1.where(a.sgscore1.between(0,1))
    h['neighbor']=a.distpsnr2-a.distpsnr1
    h['ps1_delta']=a.magnr-a.srmag1
    h['centroid']=a.distnr
    h['radius']=np.nan
    assert all(len(a)>0 and a[-1,0]-a[0,0]<=90 for a in c.values())
    p.to_parquet(OUT/'info.parquet')
    h.to_parquet(OUT/'host.parquet')
    joblib.dump((c,u),OUT/'photometry.joblib')
    print('photometry',len(c),sum(map(len,c.values())),len(u),'hosts',use.sum(),'no archive',(~p.prior_archive).sum(),flush=True)
if __name__=='__main__':build()
