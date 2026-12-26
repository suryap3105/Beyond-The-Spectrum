"""Cross-check public BTS SN types without using these flags for training or selection."""
from fetch import *

def inside(a,d,x,y):
    ra=np.deg2rad(pd.to_numeric(x,errors="coerce"))
    dec=np.deg2rad(pd.to_numeric(y,errors="coerce"))
    sep=np.sin((np.deg2rad(d)-dec)/2)**2+np.cos(np.deg2rad(d))*np.cos(dec)*np.sin((np.deg2rad(a)-ra)/2)**2
    return sep<=np.sin(np.deg2rad(3/3600)/2)**2
def norm(s):
    return s.str.lower().str.replace(r"^(?:sn|at)\s*","",regex=True).str.strip()
def corroborate(b):
    items=[]
    for year in range(2018,2027):
        f=P/f"v101_102c/sources/catalogues/SN{year}.gz" if year<=2024 else P/f"v101_102e/sources/sn{year}.gz"
        t=pd.DataFrame(json.load(gzip.open(f))).rename(columns=lambda k:k.removeprefix("d:"))
        items.append(t[["fullname","type","ra","declination"]])
    t=pd.concat(items).drop_duplicates()
    t["parent"]=norm(t.fullname)
    t=t[~t.parent.duplicated(False)].set_index("parent")
    x=t.reindex(b.parent)
    x.index=b.index
    ok=inside(b.ra_deg,b.dec_deg,x.ra,x.declination)
    b["tns_match"]=x.type.eq(b.type)&ok
    b["tns_conflict"]=x.type.notna()&~b.tns_match
    diagnostic=pd.DataFrame({"BTS":b.type,"TNS":x.type,"within_radius":ok})
    save(diagnostic[b.tns_conflict].groupby(["BTS","TNS","within_radius"]).size().reset_index(name="N"),"label_disagreements.csv")
    w=pd.read_csv(P/"v101_102r/sources/wise.csv",skipinitialspace=True,low_memory=False)
    w=w[(w.Public=="Y")&w["Spec. type"].eq("Object")&w["Spec. ID"].notna()].copy()
    w["parent"]=norm(w["IAU name"])
    c=b[["oid","parent","type","ra_deg","dec_deg"]].merge(w,on="parent")
    good=inside(c.ra_deg,c.dec_deg,c["Obj. RA"],c["Obj. DEC"])&c.type.eq(c["Obj. Type"])
    links=c.loc[good,["oid","parent","Spec. ID","Instrument","Creation date"]]
    save(links,"spectrum_links.csv")
    b["spectrum_link"]=b.oid.isin(links.oid)
    save(b.groupby(["year","family","tns_match","tns_conflict","spectrum_link"]).size().reset_index(name="N"),"label_checks.csv")
    return b
