"""Apply independent time, identity, conflict and observation gates."""
from base import *
import gzip
from scipy.spatial import cKDTree
from v8_fetch import family

def new_curves(h,x,visits,old):
    hnew=pd.read_csv(S/"intake.csv",index_col=0,float_precision="round_trip")
    hnew["v97"]=veto(hnew,old)
    tns=hnew[hnew.status.eq("ok") & ~hnew.v97].copy()
    tns["protected"]=veto(tns,protected())
    allold=h.copy()
    allold["aliases"]=allold.index+"|"+allold.parent
    tns["overlaps_later"]=veto(tns,allold)
    hnew.to_csv(R/"broker_screen.csv")
    records=[]
    for oid,r in tns.iterrows():
        raw=json.loads(gzip.decompress((S/"alerts"/(oid+".json.gz")).read_bytes()))
        d=detections(raw,r.ra,r.dec)
        d=d[(d[:,0]>=r.peak-120)&(d[:,0]<=r.peak+180)]
        d,qd=clip(d)
        visits[oid]=(d,np.empty((0,6)))
        ep=d[d[:,2].argmax(),0] if len(d) else np.nan
        records.append(dict(object_id=oid,sample="broker",parent=r.parent,ra=r.ra,dec=r.dec,truth=r.truth,
            subtype=r.subtype,redshift=r.redshift,MWEBV=r.MWEBV,available_mjd=d[:,0].max() if len(d) else np.nan,
            Q_D=qd,Q_U=qd,forced=0,n=len(d),n_g=(d[:,1]==0).sum(),n_r=(d[:,1]==1).sum(),
            peak_mag=27.5-2.5*np.log10(d[:,2].max()) if len(d) and d[:,2].max()>0 else np.nan,
            peak_snr=max(d[:,2]/d[:,3]) if len(d) else np.nan,pre_span=ep-d[0,0] if len(d) else np.nan,
            post_span=d[-1,0]-ep if len(d) else np.nan,protected=r.protected,ambiguous=r.ambiguous,
            overlaps_later=r.overlaps_later,eligible=False,has_host=False,posterior=False,
            ok_gr=usable(d),ok_thin=usable(thin(d)),ok_union=usable(d),ok_force=False))
    extra=pd.DataFrame(records).set_index("object_id")
    extra["dense"]=extra.n_g.ge(10)&extra.n_r.ge(10)&extra.pre_span.ge(10)&extra.post_span.ge(20)
    assert not set(extra.index)&set(h.index)
    for k,a in list(x.items()):
        b=np.full((len(extra),a.shape[1]),np.nan,dtype="f4")
        for i,(oid,row) in enumerate(extra.iterrows()):
            d=visits[oid][0]
            if k in ("gr","union","thin"):
                b[i]=summarize(thin(d) if k=="thin" else d,row.MWEBV)
            elif k=="z" and row.redshift>0:
                b[i]=np.r_[draws(d,row.redshift,row.MWEBV,n=1)[0],row.redshift]
        x[k]=np.vstack([a,b])
    return pd.concat([h,extra]),x

def build():
    verify_base()
    h,x,y,r,te=state()
    old=pd.read_csv(S/"v97.csv",index_col=0).query("sample=='temporal'").copy()
    old["aliases"]=old.index+"|"+old.parent.fillna("")+"|"+old.IAUID.fillna("")
    visits=joblib.load(V/"inputs"/"visits.joblib")
    h,x=new_curves(h,x,visits,old)
    h["v97"]=veto(h,old)
    h["original"]=h.eligible&h.ok_gr
    h["prior_support"]=h.Q_D & h.redshift.gt(0)
    assert h.index.is_unique and h.parent.is_unique and not h[h.original].v97.any()
    b=pd.read_csv(S/"bts_screen.csv",index_col=0).query("not ambiguous")
    b=b.reindex(h.index)
    check=np.linalg.norm(sky(h)-sky(b),axis=1)
    h["bts_match"]=h.parent.eq(b.parent)&(check<=LIMIT)&h.subtype.eq(b.subtype)
    prior=pd.read_csv(V/"inputs"/"dataset_spec_pruned.csv",index_col=0).CLASS.reindex(h.index)
    h["disputed"]=prior.notna()&prior.ne(h.subtype.replace(CONTROL))
    # TNS reports are historical facts from public pages. Never date by the spectrum exposure alone.
    t=pd.read_csv(HERE/"reports.csv",dtype={"report":str})
    t["mjd"]=(pd.to_datetime(t.time,utc=True)-pd.Timestamp("1858-11-17",tz="UTC")).dt.total_seconds()/86400
    t=t[(t.spectra>=1)&(t.mjd<=DATE)].copy()
    t=t.merge(h.reset_index()[["parent","object_id","ra","dec","subtype"]],on="parent",suffixes=("","_data"),validate="many_to_one")
    t["sep_arcsec"]=np.linalg.norm(sky(t)-sky(t.assign(ra=t.ra_data,dec=t.dec_data)),axis=1)*206264.806
    t["exact"]=t.subtype.eq(t.subtype_data)&t.sep_arcsec.le(3)
    t.to_csv(R/"report_matches.csv",index=False)
    t0=t[t.exact].sort_values("mjd").drop_duplicates("object_id").set_index("object_id")
    h.loc[~h.original,"label_available_mjd"]=t0.mjd.reindex(h.index[~h.original])
    h["disputed"]|=h.index.isin(t.loc[t.subtype.ne(t.subtype_data)|t.sep_arcsec.gt(3),"object_id"])
    reject=(h.protected|h.overlaps_later|h.ambiguous|h.v97|h.disputed)
    extra=~h.original & h.ok_gr & ~reject & h.truth.isin(CL) & h.available_mjd.le(DATE) & h.bts_match
    h["new_dated"]=extra & h.label_available_mjd.le(DATE)
    h["date_unknown"]=extra & ~h.new_dated
    h["dated"]=h.original | h.new_dated
    h["archival"]=h.dated | h.date_unknown
    h["origin"]=np.select([h.original,h.new_dated,h.date_unknown,h["sample"].eq("future")],
                           ["original","dated_addition","undated_sensitivity","later"],default="excluded")
    h["year"]=np.nan
    cat=pd.read_csv(V/"inputs"/"future.csv",index_col=0).loc[h.index[te]]
    h.loc[cat.index,"year"]=pd.to_datetime(cat.peakt+57999.5,unit="D",origin="1858-11-17").dt.year
    h["night_count"]=[len(np.unique(np.floor(visits[oid][0][:,0]))) for oid in h.index]
    h["gr_balance"]=h[["n_g","n_r"]].min(axis=1)/h.n.clip(lower=1)
    # Time-varying survey context cannot be allowed to predict the label directly.
    h["cadence"]=(h.pre_span+h.post_span)/(h.night_count-1).clip(lower=1)
    for oid in h.index[h.archival]:
        for a in visits[oid]:
            if len(a) and np.max(a[:,0])>DATE:raise ValueError("post-cut visit "+oid)
    assert h[h.dated].label_available_mjd.le(DATE).all()
    assert not h[h.archival].overlaps_later.any()
    assert not set(h.index[h.archival])&set(h.index[te])
    h.to_csv(R/"parents.csv")
    np.savez_compressed(R/"measurements.npz",ids=h.index.to_numpy(str),**x)
    table=h[h.archival].groupby(["origin","truth"]).agg(n=("parent","size"),old=("prior_support","sum"),
          with_host=("has_host","sum"),forced=("ok_force","sum"),dense=("dense","sum")).reset_index()
    table["extra_support"]=table.n-table.old
    table.to_csv(R/"population.csv",index=False)
    print(table.to_string(index=False))
    print("Additional documented labels",h.loc[h.new_dated,"subtype"].value_counts().to_dict())
    print("Three-arcsecond vetoes from V9.7",pd.read_csv(R/"broker_screen.csv").v97.sum())
if __name__=="__main__":
    build()
