"""Verify complete galaxy cones and prepare geometries. No transient classes or redshifts."""
from base import *
import fetch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
AS=180*3600/np.pi
def sphere(ra,dec):
    r,d=np.radians(ra),np.radians(dec)
    return np.column_stack((np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)))
def angle(u,v):
    return 2*np.arcsin(np.clip(np.linalg.norm(u-v,axis=1)/2,0,1))*AS
def sdss(a):
    jobs=fetch.roster()
    records=[]
    queries=[]
    for start in range(0,len(jobs),fetch.BATCH):
        rows=jobs[start:start+fetch.BATCH]
        path=fetch.CACHE/f'{start:04d}.json.gz'
        obj=json.loads(gzip.decompress(path.read_bytes()))
        assert obj['query']==sha(fetch.query(rows).encode()) and obj['n']==len(rows)
        assert set(r['idx'] for r in rows)==set(r['idx'] for r in obj['records'])
        records.extend(obj['records'])
        queries.append(dict(first=start,requests=len(rows),rows=len(obj['records']),utc=obj['utc'],
                            query_sha=obj['query'],response_sha=obj['raw_sha256'],cached_sha=digest(path)))
    g=pd.DataFrame(records)
    for key in set(g)-{'galaxy','kind','specid'}:g[key]=pd.to_numeric(g[key],errors='coerce')
    assert g.idx.notna().all() and g.nfield.notna().all() and g.groupby('idx').nfield.nunique().eq(1).all()
    field=g.groupby('idx').nfield.first().reindex(a.idx)
    assert len(field)==len(a) and field.ge(0).all()
    g=g[g.galaxy.str.fullmatch(r'\d+',na=False)].copy()
    assert len(g)>0 and g.nfield.gt(0).all() and g.r.between(8,24).all()
    assert g.ra.between(0,360).all() and g.dec.between(-90,90).all()
    xyz=sphere(a.ra,a.dec)
    g['centre_sep']=angle(sphere(g.ra,g.dec),xyz[g.idx.to_numpy(int)])
    assert g.centre_sep.le(45.02).all()
    # Keep one optical identity, veto spectroscopy when several spectra are returned.
    twins=g.duplicated(['idx','galaxy'],keep=False)
    g['repeated_spec']=twins
    g.loc[twins,['sz','se']]=np.nan
    g=g.drop_duplicates(['idx','galaxy']).reset_index(drop=True)
    g['sid']='SDSS:'+g.galaxy
    g['source']='SDSS'
    g['two_id']=''
    g['conflict_merge']=False
    g['mr_cz']=np.nan
    g['mr_err']=np.nan
    g['r_mrs']=np.nan
    f=g.frac.ge(.5)
    axis=g.devab.where(f,g.expab)
    pa=g.devpa.where(f,g.exppa)
    valid_shape=axis.gt(0)&axis.le(1)&pa.abs().le(360)&g.frac.between(0,1)
    g['q']=axis.where(valid_shape,1).clip(.2,1.)
    g['pa']=pa.where(valid_shape,0)
    g['shape_ok']=valid_shape
    g['size']=g.radius.where(g.radius.gt(0)).clip(.8,15.)
    return g,field,pd.DataFrame(queries)
def near_2mrs(a,cat):
    raw=gzip.decompress((BASE/cat['path']).read_bytes())
    assert sha(raw)==cat['uncompressed_sha256']
    assert ('publication_date='+cat['release']).encode() in raw
    lines=[s for s in raw.decode('utf8',errors='replace').splitlines() if s.strip() and not s.startswith('#')]
    m=pd.read_csv(io.StringIO('\n'.join(lines[:1]+lines[3:])),sep='\t',skipinitialspace=True,dtype={'ID':str})
    assert len(m)==44599 and m.ID.is_unique
    m['ID']=m.ID.str.strip()
    vx=sphere(a.ra,a.dec)
    vy=sphere(m.RAJ2000,m.DEJ2000)
    pairs=cKDTree(vx).sparse_distance_matrix(cKDTree(vy),2*np.sin(45/(2*AS)),output_type='coo_matrix')
    h=m.iloc[pairs.col].reset_index(drop=True)
    r=(10.**h.Riso)*np.sqrt(h['b/a'])
    t=pd.DataFrame(dict(idx=pairs.row,ra=h.RAJ2000,dec=h.DEJ2000,centre_sep=angle(vx[pairs.row],vy[pairs.col]),
        source='2MRS',two_id=h.ID,sid='2MRS:'+h.ID,mr_cz=pd.to_numeric(h.cz,errors='coerce'),
        mr_err=pd.to_numeric(h.e_cz,errors='coerce'),r_mrs=r,pa=0.,q=1.,shape_ok=False,conflict_merge=False,
        size=r.where(r.gt(0)).clip(.8,15.)))
    keep=a.TwoMRS_prior.to_numpy()[t.idx.to_numpy()]
    return t[keep].reset_index(drop=True)
def merge(g,t):
    groups=g.groupby('idx').indices
    gone=[]
    for key,ir in t.groupby('idx').indices.items():
        if key not in groups:continue
        ig=groups[key]
        x=g.iloc[ig]
        y=t.iloc[ir]
        d=2*AS*np.arcsin(cdist(sphere(x.ra,x.dec),sphere(y.ra,y.dec))/2)
        for j,i in enumerate(ir):
            k=d[:,j].argmin()
            if d[k,j]>2:continue
            if (d[:,j]<=2).sum()!=1 or (d[k,:]<=2).sum()!=1:
                g.loc[ig[d[:,j]<=2],'conflict_merge']=True
                t.loc[i,'conflict_merge']=True
                continue
            row=ig[k]
            g.loc[row,'source']='SDSS+2MRS'
            for name in ['two_id','mr_cz','mr_err','r_mrs']:g.loc[row,name]=t.loc[i,name]
            if pd.isna(g.loc[row,'size']):
                g.loc[row,['size','pa','q','shape_ok']]=[t.loc[i,'size'],0.,1.,False]
            gone.append(i)
    return pd.concat([g,t.drop(index=gone)],ignore_index=True).sort_values(['idx','sid']).reset_index(drop=True)
def main():
    c=check('catalogue.py','fetch.py','schema.py')
    verify(D/'prefix')
    a=pd.read_parquet(D/'prefix/events.parquet')
    allowed(a)
    g,field,queries=sdss(a)
    t=near_2mrs(a,c['sources']['TwoMRS'])
    allg=merge(g,t)
    assert not allg.duplicated(['idx','sid']).any()
    dest=D/'cones'
    dest.mkdir()
    write(dest/'batches.csv',queries)
    write(dest/'field.csv',field.rename('nearby_sources').reset_index())
    allg.to_parquet(dest/'galaxies.parquet',index=False)
    seal(dest,n=len(a),sdss_rows=len(g),twomrs_rows=len(t),batches=len(queries),columns=list(allg.columns),
        verified_cones=len(field),source2=c['sources']['TwoMRS'],source1=c['sources']['SDSS_DR14'])
    print('Verified all cone IDs and separations.',len(queries),'batches',len(g),'SDSS and',len(t),'timely 2MRS candidate pairs')
if __name__=='__main__':main()
