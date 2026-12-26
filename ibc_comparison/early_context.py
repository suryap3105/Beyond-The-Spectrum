"""Match only historical objects. Exclude transient labels, source identifiers and archive flags."""
from early_sources import *
from early_wise import positions
import hashlib

def gather(p):
    batches=[]
    seen=[]
    for path in sorted((ROOT/'alert').glob('*.csv.gz')):
        m=json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()==m['sha']
        seen+=m['ids']
        b=pd.read_csv(path,low_memory=False)
        assert len(b)==m['rows']
        b.columns=[k.split(':')[-1] for k in b]
        batches.append(b)
    assert len(set(seen))==len(seen) and set(seen)==set(p.oid)
    f=pd.concat(batches,ignore_index=True).rename(columns={'objectId':'oid'})
    f['mjd']=pd.to_numeric(f.jd)-2400000.5
    f['dt']=f.mjd-f.oid.map(p.set_index('oid').start)
    f=f[f.dt.between(-60,90)&f.fid.isin([1,2])].copy()
    return f

def upper(p,c,f):
    a=pd.read_parquet(ROOT/'upper_cache.parquet')
    extra=f[f.tag.eq('upperlim')&f.dt.between(-60,-2/86400)&f.diffmaglim.between(15,24)][a.columns]
    q=pd.concat([a,extra],ignore_index=True).drop_duplicates()
    q['band']=q.fid-1
    q['parent']=q.oid.map(p.reset_index().set_index('oid').parent)
    q['night']=np.floor(q.mjd)
    # Keep the deepest exposure on each filter-night. Resolve exposure conflicts in favor of detections.
    q=q.sort_values(['parent','band','night','diffmaglim']).drop_duplicates(['parent','band','night'],keep='last')
    valid=f[f.tag.eq('valid')]
    times={(o,b):v.mjd.values for (o,b),v in valid.groupby(['oid','fid'])}
    keep=[]
    for (o,b),g in q.groupby(['oid','fid']):
        u=times.get((o,b))
        if u is not None:g=g[np.min(abs(g.mjd.values[:,None]-u),axis=1)>2/86400]
        keep.append(g)
    q=pd.concat(keep,ignore_index=True)
    q['flux']=10**(.4*(27.5-q.diffmaglim))
    assert q.dt.lt(0).all() and q.dt.ge(-60).all()
    q.to_parquet(ROOT/'limits.parquet')
    print('upper',len(q),q.parent.nunique(),'added by Fink',len(set(q.oid)-set(a.oid)),flush=True)

def hosts(p,f):
    # Signed/sentinel values in the public alert fields are invalid catalogue entries.
    a=pd.read_csv(BASE/'v101_102r/sources/context.csv.gz').rename(columns={'objectId':'oid'})
    a=a[a.oid.isin(p.oid)].copy()
    dt=a.jd-2400000.5-a.oid.map(p.set_index('oid').start)
    a=a[dt.between(-60,90)]
    q=pd.concat([a,f[f.tag=='valid']],ignore_index=True).drop_duplicates(['oid','jd','fid'])
    q=q[q.distpsnr1.between(0,5)].copy()
    for k in ['sgmag1','srmag1','simag1','szmag1','magnr']:
        q[k]=q[k].where(q[k].between(11,25))
    for k in ['distpsnr2','distnr']:
        q[k]=q[k].where(q[k].between(0,40))
    q=q.groupby('oid')[['sgmag1','srmag1','simag1','szmag1','magnr','sgscore1','distpsnr1','distpsnr2','distnr']].median()
    q=q.reindex(p.oid);q.index=p.index
    h=pd.read_csv(V/'inputs/host_associations.csv.gz').set_index('oid')
    h=h[h.accepted.eq(True)&h.separation.between(0,15)].reindex(p.oid)
    h.index=p.index
    out=pd.DataFrame(index=p.index)
    match=q.sgscore1.between(0,.7)&q.distpsnr1.le(3.5)
    for name,alias,ext in [('g','sgmag1',p.ext0),('r','srmag1',p.ext1),('i','simag1',.75*p.ext1)]:
        out[name]=h[name].fillna(q[alias].where(match))-ext
    out['gr']=out.g-out.r
    out['ri']=out.r-out.i
    out['gi']=out.g-out.i
    out['iz']=out.i-q.szmag1.where(match)+.55*p.ext1
    out['offset']=h.separation.fillna(q.distpsnr1.where(match))
    out['radius']=h.radius.where(h.radius.between(.1,60))
    out['sep_norm']=h.offset_radii
    out['isolation']=h.next_offset-h.offset_radii
    out['brightness']=out.r+2.5*np.log10(2*np.pi*out.radius**2)
    out['star']=q.sgscore1.where(q.sgscore1.between(0,1))
    out['neighbor']=q.distpsnr2-q.distpsnr1
    out['ps1_delta']=q.magnr-q.srmag1
    out['centroid']=q.distnr
    files=list((ROOT/'allwise').glob('*.csv.gz'))
    if files:
        coords=positions()
        assert len(files)==len(range(0,len(coords),500))
        w=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        w=w.sort_values('angDist').drop_duplicates('seq').set_index('seq').reindex(range(len(p)))
        w.index=p.index
        clean=w.ccf.astype(str).str.replace(r'\.0$','',regex=True).str.zfill(4)
        for i in range(1,4):
            key=f'W{i}mag'
            out['w'+str(i)]=w[key].where(w['e_'+key].between(.001,.35)&clean.str[i-1].eq('0')&w.angDist.le(3.5))
        out['w12']=out.w1-out.w2
        out['w23']=out.w2-out.w3
        out['rw']=out.r-out.w1
    out.to_parquet(ROOT/'host.parquet')
    print('host',out.count().to_dict(),flush=True)

if __name__=='__main__':
    p=cohort()
    c=joblib.load(ROOT/'detections.joblib')
    f=gather(p)
    upper(p,c,f)
    hosts(p,f)

