"""Native measurement masks. Never pass the derived views to a classifier."""
from common import *
from scipy.optimize import linear_sum_assignment

LEADS=["OGLE-2013-SN-091","OGLE-2013-SN-134"]
KEY=["system","instrument","telescope","observatory","source","corrected","kcorrected","scorrected","mcorrected"]
VIEWS=["original","matched","no_early","no_late","one_band"]


def paired(v,donor):
    band=v.band.value_counts().rename_axis("name").reset_index(name="n").sort_values(["n","name"],ascending=[False,True]).name.iloc[0]
    anchor=v[v.band==band].sort_values(["mag","mjd"]).mjd.iloc[0]
    z=v[v.mjd.between(anchor-30,anchor+60)].copy()
    if z.night.nunique()<6 or z.mjd.max()-z.mjd.min()<10:return []
    z["day"]=z.mjd-z.mjd.min()
    a=z.groupby("night").day.min()
    dist=abs(a.to_numpy()[:,None]-donor[None,:])
    i,j=linear_sum_assignment(np.where(dist<=1.5,dist,1.e6))
    good=dist[i,j]<=1.5
    mapping=dict(zip(a.index[i[good]],donor[j[good]]))
    matched=z[z.night.isin(mapping)].copy()
    matched["donor_day"]=matched.night.map(mapping)
    third=z.day.max()/3
    groups=[z,matched,z[z.day>=third],z[z.day<=2*third],z[z.band==band]]
    return [(k,g.copy(),band,anchor,z.band.nunique()) for k,g in zip(VIEWS,groups)]


def run(out):
    roster=pd.read_csv(D/"identity/screen.csv",keep_default_na=False)
    v=pd.read_csv(D/"archive/photometry.csv.gz",keep_default_na=False,dtype=str)
    v=v[v.oid.isin(roster.oid[roster.source=="Khakpash"]) & v.usable_measurement.eq("True")].copy()
    for k in ("err","mjd","mag"):v[k]=v[k].astype(float)
    ogle=v.oid.isin(LEADS) & v.band.eq("I") & v.system.eq("Vega") & v.source.eq("6,7")
    v=v[(v.native_metadata.eq("True")|ogle) & v.err.le(1/(.4*np.log(10)*5))].copy()
    v["native_group"]=v[KEY].apply(lambda r:json.dumps(r.tolist(),separators=(",",":")),axis=1)
    v["night"]=np.floor(v.mjd).astype(int)
    v["measurement"]=v.measurement.astype(int)
    v=v.sort_values(["oid","mjd","err","measurement"])
    v=v.drop_duplicates(["oid","native_group","band","mjd"])
    counts=v.groupby(["oid","native_group"]).night.nunique().rename("nights").reset_index()
    chosen=counts.sort_values(["oid","nights","native_group"],ascending=[True,False,True]).drop_duplicates("oid")
    v=v.merge(chosen,on=["oid","native_group"],validate="many_to_one")
    donor,=pd.read_csv(OLD/"paired/support.csv").donor.dropna().unique()
    d=pd.read_csv(OLD/"bank/ztf_visits.csv")
    d=d.loc[d.oid==donor]
    times=d.groupby(np.floor(d.mjd)).day.min().to_numpy()
    rows=[];members=[]
    for oid,g in v.groupby("oid"):
        for name,w,b,t,n in paired(g,times):
            w=w.assign(view=name,partition="quarantine")
            members.append(w)
            rows.append(dict(oid=oid,view=name,partition="quarantine",anchor_band=b,sampled_peak=t,
                  nights=w.night.nunique(),measurements=len(w),bands=w.band.nunique(),span=w.mjd.max()-w.mjd.min(),
                  donor=donor if name=="matched" else "",paired_colour_test=name=="one_band" and n>1,
                  before=int((w.mjd<t).sum()),after=int((w.mjd>t).sum()),training_approved=False))
    m=pd.concat(members,ignore_index=True)
    a=pd.DataFrame(rows)
    assert set(LEADS)<=set(a.oid) and a.groupby("oid").size().eq(5).all()
    assert not m.duplicated(["view","oid","measurement"]).any()
    out.mkdir()
    write(out/"membership.csv.gz",m)
    write(out/"support.csv",a)
    write(out/"summary.csv",a.groupby("view").agg(parents=("oid","size"),measurements=("measurements","sum"),
          median_nights=("nights","median"),multi_band=("bands",lambda b:int((b>1).sum()))).reset_index())
    previous.dump(out/"inputs.json",{str(f.relative_to(R)):sha(f) for f in
       [D/"DESIGN.md",D/"views.py",D/"identity/screen.csv",D/"archive/photometry.csv.gz",OLD/"bank/ztf_visits.csv",OLD/"paired/support.csv"]})
    print(a[a.oid.isin(LEADS)][["oid","view","nights","measurements","before","after"]].to_string(index=False))
    print(len(a),len(m),a.paired_colour_test.sum())

if __name__=="__main__":run(Path(sys.argv[1]))
