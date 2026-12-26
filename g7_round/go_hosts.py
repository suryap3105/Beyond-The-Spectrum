"""Blind catalogue adapter to the archived assignment functions."""
from go_common import *
import gzip,io
import pandas as pd,numpy as np
from scipy.special import ndtr,ndtri
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import blind_adapter as ba
AS=180*3600/np.pi
D=H
dest=Q/'hosts'
raw=Q/'ps1.csv'
rowcount=36065
def galaxy_observations(a):
    fields='galaxy ra dec sz se zw kind specid specmjd conflict_merge repeated_spec'.split()
    frames=[]
    for f,h in [(H/'cones/galaxies.parquet','1e55eb049d2ef169c1154c001f3d2c43c83540afa3edf40590b117c57f146d41'),
                (C/'hosts/sdss.parquet','2d00b0bb6243c2458818117c4d0cf04c38bb582c9d6d77fcfe39e83c62eaaa70')]:
        obs=pd.read_parquet(pin(f,h),columns=fields)
        frames.append(obs[obs.galaxy.notna()].copy())
    s=pd.concat(frames,ignore_index=True).drop_duplicates()
    s.loc[s.duplicated('galaxy',keep=False),'conflict_merge']=True
    s=s.drop_duplicates('galaxy').reset_index(drop=True)
    pairs=cKDTree(sphere(a.ra,a.dec)).sparse_distance_matrix(cKDTree(sphere(s.ra,s.dec)),2*np.sin(45/(2*AS)),output_type='coo_matrix')
    rows=s.iloc[pairs.col].reset_index(drop=True)
    rows['idx']=pairs.row
    rows['kind']=rows.kind.astype(object)
    return rows,len(s)
def main():
    card=frozen()
    commit_file('G7_HOSTS.md');commit_file('G7_STRM.sql')
    assert verify(A)['rates_pass'] and not dest.exists() and not W.exists() and not B.exists()
    verify(Q/'extraction')
    pin(raw,'28d14bc491e7e8551c77e4451a2b6b2989034093349c4b698a8f82e227067fcc')
    assert inventory('HEAD')[raw.as_posix()]==git('hash-object',str(raw))
    pin(H/'catalogue.py','6cbc8e21de47a67aaa227b583047c49bbd8c3814479b468cb978cd2fa98a2430')
    functions(H/'catalogue.py',['sphere','angle'],globals())
    functions(H/'b_match.py',['attach'],globals())
    functions(H/'match.py',['offset','geometry','associate','distance'],globals())
    cfg=read(H/'H0_CONFIG.json')
    p=pd.read_parquet(A/'support.parquet')
    assert p.index.tolist()==manifest()[0]
    a=p[['idx','ra','dec','peak_year','start','peak']].reset_index(drop=True).rename(columns={'peak_year':'year','peak':'apparent_peak'})
    a['parent']=p.index.to_numpy()
    assert a.idx.tolist()==list(range(956))
    q=pd.read_csv(Q/'extraction/centres.csv',float_precision='round_trip')
    assert q.equals(a[['idx','ra','dec']])
    a['stage']='evaluation'
    a['trigger_utc']=pd.to_datetime(a.start,unit='D',origin='1858-11-17')
    assert a.trigger_utc.gt('2020-10-08').all()
    a['TwoMRS_prior']=a.trigger_utc.gt('2017-09-19')
    sd,total=galaxy_observations(a)
    text=code(H/'b_match.py')
    body=text[text.index('    v=pd.read_csv'):text.index('    allowed(a)')]
    body=body.replace('int(sys.argv[2])','rowcount').replace("pd.read_parquet(D/'cones/galaxies.parquet')","observations")
    part=code(H/'photo_screen.py')
    date=part[part.index('def dated'):part.index('def match')]
    date=date.replace("    verify(D/'cones')","").replace("pd.read_parquet(D/'cones/galaxies.parquet')","observations")
    derive=part[part.index('    host=g.reindex'):part.index("    out=D/'leak'")]
    env={**globals(),'sha':lambda data:hashlib.sha256(data).hexdigest(),'config':cfg,'par':cfg['distance'],'observations':sd}
    functions(H/'catalogue.py',['near_2mrs'],env)
    exec(date+'\ndef assign(a):\n'+body+'    g=dated(a,g)\n'+derive+'    return f,a,v,g,outside\n',env)
    f,m,v,g,outside=env['assign'](a)
    for key in ['status','trigger_utc','ps1_overlap','field_supported','east','west']:f[key]=m[key]
    assert f.timely.all() and not f.ps1_overlap.any() and (f.spec_mjd.dropna()<np.floor(m.start[f.spec_mjd.notna()])).all()
    assert len(v) and len(g) and len(f)==956 and f.associated.any() and f.photo_z.notna().any()
    assert (f.parent==a.parent).all() and (f.idx==a.idx).all()
    f=f.set_index('parent',verify_integrity=True).rename_axis('oid')
    features=ba.host_inputs(f,card['hosts'])
    assert features.index.equals(p.index)
    info=dict(job=120046249,raw_sha=sha(raw),rows=rowcount,outside=int(outside),n=len(f),sdss_unique=total,
        sdss_in_cones=len(sd),sdss_centres=int(sd.idx.nunique()),status=f.status.value_counts().to_dict(),
        methods=f.method.value_counts().to_dict(),ps1_z=int(f.photo_z.notna().sum()),available=features.count().to_dict(),
        all_timely=bool(f.timely.all()),imaging_overlap=int(f.ps1_overlap.sum()),labels=False)
    dest.mkdir()
    f.to_parquet(dest/'features.parquet')
    sd.to_parquet(dest/'sdss_matches.parquet',index=False)
    seal(dest,**info)
    print(json.dumps(info,indent=2))
if __name__=='__main__':main()
