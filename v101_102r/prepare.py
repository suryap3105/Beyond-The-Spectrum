"""Reconstruct development parents without opening later labels. Keep weak historical evidence separate."""
from source import *
import joblib
def context(h):
    c=pd.read_csv(S/"context.csv.gz",float_precision="round_trip")
    c=c[c.objectId.isin(h.index)].copy()
    anchor=h.loc[c.objectId]
    c["mjd"]=c.jd-2400000.5
    c["sep"]=np.linalg.norm(B.sky(c)-B.sky(anchor),axis=1)*206264.806
    # The nearest PS1 source is only a proxy. Do not treat a catalogue neighbour as a verified host.
    valid=(c.sep<=3)&c.mjd.le(anchor.last_visit.values)&c.mjd.ge(anchor.first_visit.values)
    valid&=c[["sgmag1","srmag1","simag1"]].apply(lambda a:a.between(10,25)).all(axis=1)
    valid&=c.sgscore1.between(0,.5)&c.distpsnr1.between(0,5)&((c.distpsnr2<0)|(c.distpsnr2>=1.5*c.distpsnr1))
    v=c[valid].sort_values(['mjd','fid']).drop_duplicates("objectId").set_index("objectId").reindex(h.index)
    return pd.DataFrame(dict(alert_mjd=v.mjd,near_gr=v.sgmag1-v.srmag1,near_ri=v.srmag1-v.simag1,
        near_r=v.srmag1,offset=v.distpsnr1,star_score=v.sgscore1),index=h.index)
def build():
    R.mkdir(exist_ok=True)
    h,old=history()
    # Unknown acquisition probabilities remain missing. Only the new draw has a known random sampling design here.
    j=pd.read_csv(S/"frame.csv",index_col=0,float_precision="round_trip")
    status=pd.read_csv(S/"fetch.csv",index_col=0)
    assert set(j.index[j.request])==set(status.index)
    controls=j.loc[status.index].copy()
    controls['reason']=status.status
    v=C.curves(h)
    extra=[]
    for oid,b in controls[controls.reason=='ok'].iterrows():
        raw=json.loads(gzip.decompress((S/'alerts'/(oid+'.json.gz')).read_bytes()))
        d=B.detections(raw,b.ra,b.dec)
        d=d[(d[:,0]>=b.peak-120)&(d[:,0]<=min(DATE,b.peak+180))]
        if not len(d):controls.loc[oid,'reason']='no_visits';continue
        d,q=B.clip(d)
        if not B.usable(d):controls.loc[oid,'reason']='insufficient';continue
        assert V.qd(d)==q
        v[oid]=(d,np.empty((0,6)))
        extra.append(dict(object_id=oid,parent=b.parent,ra=b.ra,dec=b.dec,truth=b.truth,subtype=b.subtype,
           MWEBV=b.MWEBV,sample="control",Q_D=q,original=False,dated=False,prior_support=False,
           label_available_mjd=b.evidence_mjd,redshift=b.snapshot_z,has_host=False,ok_gr=True,
           request_probability=b.request_probability,origin="random_control"))
        controls.loc[oid,'reason']='admitted'
    controls.to_csv(R/'control_screen.csv')
    cn=pd.DataFrame(extra).set_index("object_id")
    assert not B.veto(cn,h).any()
    e=pd.read_csv(S/"evidence.csv",index_col=0,float_precision="round_trip")
    add=h.date_unknown&h.index.isin(e.index[e.qualifies_snapshot])
    c=pd.concat([h[h.dated|add],cn],axis=0).join(e)
    assert c.index.is_unique and c.parent.is_unique and not B.veto(c,old).any() and not B.veto(c,B.protected()).any()
    assert not B.veto(c,h[h['sample']=='future']).any()
    assert (cKDTree(B.sky(c)).query(B.sky(c),k=2)[0][:,1]>B.LIMIT).all()
    c.loc[~c.dated,'label_available_mjd']=c.loc[~c.dated,'evidence_mjd']
    c.loc[c.original,'label_available_mjd']=np.maximum(60384.,c.loc[c.original,'label_available_mjd'])
    assert c.label_available_mjd.le(DATE).all() and not c.loc[~c.dated,'conflict'].any()
    c['origin']=np.where(c.origin.eq('undated_sensitivity'),'snapshot',c.origin)
    c['clean']=~c.conflict
    c['source']=np.select([c.original,c.dated,c["sample"]=="control",c.wise],
                    ["release","registry","random","spectra"],default="secondary")
    roles=pd.read_csv(ROOT/'v105/results/roles.csv',index_col='id').reindex(c.index)
    c['fold']=roles.fold;c['calibration']=roles.calibration_half
    rng=np.random.default_rng(101205)
    for k,u in c[~c.dated].groupby(["source","truth","Q_D"]):
        ids=rng.permutation(u.index)
        c.loc[ids,'fold']=(np.arange(len(u))+rng.integers(5))%5
        c.loc[ids,'calibration']=rng.integers(0,2,len(u)).astype(bool)
    c['fold']=c.fold.astype(int);c['calibration']=c.calibration.astype(bool)
    curves=[]
    for oid in c.index:
        d=np.ascontiguousarray(v[oid][0],float)
        assert B.usable(d) and d[:,0].max()<=DATE and np.all(np.diff(d[:,0])>=0)
        curves.append(d)
    c["first_visit"]=[d[0,0] for d in curves];c["last_visit"]=[d[-1,0] for d in curves]
    c["detection"]=[d[d[:,2]/d[:,3]>=3,0].min() for d in curves]
    c["nights"]=[len(np.unique(np.floor(d[:,0]))) for d in curves]
    c["peak_snr"]=[(d[:,2]/d[:,3]).max() for d in curves]
    c["peak_mag"]=[27.5-2.5*np.log10(d[:,2].max()) for d in curves]
    c["era"]=pd.to_datetime(c.detection,unit="D",origin="1858-11-17").dt.year
    c=c.join(context(c))
    c["has_proxy"]=c.alert_mjd.notna()
    c["asof"]=np.minimum(c.detection+90,DATE)
    c["z_by90"]=c.z_bound.le(c["asof"])
    c["proxy_by90"]=c.alert_mjd.le(c["asof"])&(mjd('2024-03-20')<=c["asof"])
    c["redshift_receipt"]=np.nan;c["host_receipt"]=np.nan
    c["z_bound_source"]=np.select([c.published_z,c.wise&c.z_bound.notna()&(c.z_bound<60500),c.z_bound.notna()],
                                  ['Zenodo10798425','spectral_snapshot','table_snapshot'],default='unknown')
    fields="parent sample truth subtype ra dec MWEBV Q_D original prior_support dated clean origin source fold calibration label_available_mjd request_probability first_visit last_visit detection nights peak_snr peak_mag era asof spectrum spectrum_record sep conflict wise training tests evidence_mjd z_bound_source snapshot_z z_bound published_z has_host has_proxy alert_mjd near_gr near_ri near_r offset star_score z_by90 proxy_by90 redshift_receipt host_receipt".split()
    c[fields].to_csv(R/"roster.csv")
    joblib.dump(curves,R/'curves.joblib',compress=1)
    d=c[c.clean]
    d.groupby(["source","era","truth","Q_D"],dropna=False).agg(n=("parent","size"),
        proxy=("has_proxy","sum"),distance=("snapshot_z","count"),public_z_by90=("z_by90","sum"),proxy_by90=("proxy_by90","sum")).reset_index().to_csv(R/"admission.csv",index=False)
    screen=h[h.date_unknown].join(e)
    screen['decision']=np.select([screen.conflict,screen.qualifies_snapshot],['quarantine','snapshot_only'],default='missing')
    screen[['parent','truth','subtype','Q_D','priority','decision','evidence_mjd','sep','spectrum','spectrum_record']].to_csv(R/'missing_dates.csv')
    for k,df in [('retained',d),('quarantined',c[c.conflict])]:
        print(k,df.groupby(['source','truth']).size().unstack(fill_value=0),flush=True)
    print("Proxy, distance, early bounds",d[['has_proxy','snapshot_z','z_by90','proxy_by90']].assign(snapshot_z=d.snapshot_z.gt(0)).sum(),flush=True)
if __name__=="__main__":build()
