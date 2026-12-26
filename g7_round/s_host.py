"""Generate only the cleared 2020 PS1 feature block. No access to training outcomes or scores."""
from s_roster import d,save,code,Path,ast,np,pd
import sys
from scipy.special import ndtr,ndtri
AS=180*3600/np.pi

def setup():
    for p in ['S_CATALOGUE.md','s_host.py','S_STRM.sql','preflight/centres.csv','S_PREREGISTRATION.md']:
        d.committed(Path(p))
    for f,names in [('catalogue.py',['sphere','angle']),('match.py',['offset','geometry','associate','distance'])]:
        tree=ast.parse(code(d.host/f))
        tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(tree.body)==len(names)
        exec(compile(tree,f,'exec'),globals())
    text=code(d.host/'b_match.py')
    part=text[text.index('    v=pd.read_csv'):text.index('    for k,n in [(25,')]
    exec('def project(a,raw,n,config):\n'+part.replace('int(sys.argv[2])','n')+'    return a,g,outside\n',globals())
    d.committed(d.host/'H0_CONFIG.json',d.host)
    return d.read(d.host/'H0_CONFIG.json')
def run(path,n,digest,job):
    cfg=setup()
    assert path.resolve().parent==Path('catalogue').resolve()
    d.pinned(path,digest)
    z=Path('inputs/parents.parquet')
    d.pinned(z,d.read(Path('inputs/receipt.json'))['files'][z.name])
    m=pd.read_parquet(z,columns=['manifest_row','year','ra','dec','trigger','peak']).reset_index()
    a=m[m.year==2020].sort_values('manifest_row').reset_index(drop=True)
    a['idx']=np.arange(len(a))
    q=pd.read_csv('preflight/centres.csv',float_precision='round_trip')
    assert q.equals(a[['idx','ra','dec']]) and len(q)==604
    a['trigger_utc']=a.trigger
    a['stage']='development'
    a,g,outside=project(a,path,n,cfg)
    assert not a.ps1_overlap.any() and not a.timely.any()
    h=g.reindex(a.galrow.to_numpy()).reset_index(drop=True)
    assert h.idx.notna().eq(a.associated).all() and h.idx.dropna().eq(a.idx[a.associated]).all()
    good=h.extraZ.eq(0)&h.z_phot.between(.001,1)&h.z_photErr.gt(0)&h.z_photErr.le(.1)
    f=a[['parent','idx','status','associated','timely','ps1_overlap']].copy()
    f['redshift']=h.z_phot.where(good)
    f['sigma_z']=h.z_photErr.where(good)
    m=distance(f.redshift,f.sigma_z,a.peak,cfg['distance'])
    f['peak_abs']=m.M_50
    f['peak_err']=m.M_sigma68
    red=h.rKronMag.where(h.rKronMag.between(0,35))
    blue=h.gKronMag.where(h.gKronMag.between(0,35))
    f['gr']=blue-red
    f['luminosity']=-.4*(red-m.DM_50-4.65)
    f['dlr']=a.best_d.where(a.associated)
    assert not f.loc[~f.associated,'redshift':'dlr'].notna().any().any()
    root=Path('host2020')
    root.mkdir()
    f.set_index('parent',verify_integrity=True).to_parquet(root/'features.parquet')
    receipt=dict(job=job,rows=n,outside=int(outside),n=len(f),associated=int(f.associated.sum()),
        timed=int(f.timely.sum()),photoz=int(good.sum()),status=f.status.value_counts().to_dict(),
        implementation=d.audit['implementation'],source=digest,columns=d.read(Path('S_CONFIG.json'))['host'],
        features_sha256=d.sha(root/'features.parquet'))
    save(root/'receipt.json',receipt)
    print(receipt)
if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
