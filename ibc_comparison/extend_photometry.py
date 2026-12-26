"""Extend signed observations through day 90. Keep broker detections separate from forced data."""
from extend_fetch import OUT
from early_sources import BASE,V,ROOT,cohort,all_forced,clip,joblib,pd,np,json,CUT
from early_context import gather
import hashlib
from extend_sample import sky,cKDTree

def read(kind,oids):
    frames=[]
    seen=[]
    for path in sorted((OUT/kind).glob('*.csv.gz')):
        meta=json.loads(path.with_suffix('.json').read_text())
        assert meta['sha']==hashlib.sha256(path.read_bytes()).hexdigest()
        seen+=meta['ids']
        q=pd.read_csv(path)
        assert len(q)==meta['n']
        if len(q):frames.append(q)
    assert len(seen)==len(set(seen)) and set(seen)==set(oids)
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()

def detections(a):
    if a.empty:return {}
    a=a.rename(columns={k:k.split(':')[-1] for k in a}).rename(columns={'objectId':'oid'}).copy()
    if 'jd' in a:a['mjd']=a.jd-2400000.5
    good=(a.fid.isin([1,2])&a.magpsf.between(10,24)&a.sigmapsf.between(.001,.22)&
          a.isdiffpos.astype(str).str.lower().isin(['1','1.0','t','true'])&a.rb.ge(.5))
    if 'dubious' in a:good&=a.dubious.fillna(False).eq(False)
    a=a[good].copy()
    a['flux']=10**(.4*(27.5-a.magpsf))
    a['error']=.4*np.log(10)*a.flux*a.sigmapsf
    return {oid:np.c_[t.mjd,t.fid-1,t.flux,t.error] for oid,t in a.groupby('oid')}

def extras(v):
    a=pd.read_csv(OUT/'candidates.csv',index_col='parent')
    f,d,rest=[detections(read(tag,a.oid)) for tag in ['fink','detect','rest']]
    out={}
    for k,r in a.iterrows():
        values=[x[r.oid] for x in [d,f,rest] if r.oid in x]
        if r.oid in v:values.append(v[r.oid][0][:,:4])
        if not values:continue
        obs=np.vstack(values)
        obs=obs[np.abs(obs[:,0]-r.peak_mjd)<=100]
        obs=obs[np.lexsort((obs[:,3],obs[:,0],obs[:,1]))]
        if not len(obs):continue
        use=np.r_[True,(np.diff(obs[:,1])!=0)|(np.diff(obs[:,0])>2./86400)]
        c=clip(obs[use],r.peak_mjd-12)
        if c is None or len(c)<3 or c[0,0]+90>=CUT:continue
        out[k]=c
    t=a.loc[list(out)].copy()
    t['start']=[out[k][0,0] for k in t.index]
    t['n']=[len(out[k]) for k in t.index]
    t['survey']='ZTF'
    t['source']='BTS additional'
    t['status']='train'
    t['catalog']=t.z
    t['y']=t.family.eq('Ibc').astype(int)
    t['zp']=27.5
    print('additional',pd.crosstab(t.label,t.archive_match),flush=True)
    t.to_csv(OUT/'training_extra.csv')
    return t,out

def broker(p):
    q=read('force',p.oid)
    paths=[BASE/x for x in ['v101_102a/sources','v101_102b/sources/tap','v101_102b/sources/more','v101_102d/sources/tap']]
    raw=[q] if len(q) else []
    for src in paths:
        for file in sorted(src.glob('*forced_photometry*.csv.gz')):
            a=pd.read_csv(file)
            a=a[a.oid.isin(p.oid)]
            if len(a):raw.append(a)
    data=pd.concat(raw,ignore_index=True).drop_duplicates(['oid','fid','pid'])
    ok=(data.procstatus.eq(0)&data.dubious.astype(str).str.lower().eq('false')&data.isdiffpos.isin([-1,1])
        &data.mag.between(10,40)&data.e_mag.gt(0)&data.sciinpseeing.between(.5,4.5))
    if 'programid' in data:ok&=data.programid.fillna(1).eq(1)
    a=data[ok]
    print('TAP',len(q),'including archive after quality cuts',len(a),flush=True)
    for oid,t in a.groupby('oid'):
        amp=10**(.4*(27.5-t.mag))
        yield oid,np.c_[t.mjd,t.fid-1,t.isdiffpos*amp,.4*np.log(10)*amp*np.hypot(t.e_mag,.03)],'ALeRCE'

def run():
    v=joblib.load(V/'inputs/visits.joblib')
    p=pd.read_csv(ROOT/'objects.csv',index_col='parent',float_precision='round_trip')
    c=joblib.load(ROOT/'detections.joblib')
    t,m=extras(v)
    keep=p.source.ne('ATLAS')
    p=pd.concat([p[keep],t])
    late=p[p.status.eq('later')]
    assert p.index.is_unique and p.oid.is_unique and (p[p.status.eq('train')].start+90).max()<late.start.min()
    if len(t):assert cKDTree(sky(late)).query(sky(t))[0].min()*206264.8>10
    c.update(m)
    p.to_csv(OUT/'objects.csv')
    joblib.dump({k:c[k] for k in p.index},OUT/'visits.joblib')
    core=cohort()
    extra=list(broker(core))
    valid=gather(core)
    for oid,x in detections(valid[valid.tag.eq('valid')]).items():
        extra.append((oid,x,'Fink detection'))
    all_forced(p,c,v,stop=90,destination=OUT,supplement=extra)
    a=pd.read_parquet(OUT/'forced.parquet')
    later=a[a.parent.isin(late.index)]
    print('later',later.groupby('source').agg({'parent':'nunique','flux':'size'}),flush=True)
    print('eligible events',later.parent.nunique(),flush=True)

if __name__=='__main__':run()

