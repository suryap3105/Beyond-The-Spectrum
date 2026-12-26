"""Additional observations. These archives never alter the primary time split."""
import hashlib
import tarfile
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd
import joblib
from scipy.spatial import cKDTree
from cohort import protected, veto, sky, summarize, usable, TARGETS, aliases
from study import F, O, I, CL
from models import decisions

def check(f,md):
    p=I/f
    if hashlib.md5(p.read_bytes()).hexdigest()!=md:
        raise ValueError(f)
    return p

def audit(h,hist,nuclear):
    h=h.copy()
    h["protected"]=veto(h,protected())
    h["prior"]=veto(h,hist)
    h["nuclear_overlap"]=veto(h,nuclear)
    h["ambiguous"]=h.index.duplicated(False)|h.parent.duplicated(False)|(
        cKDTree(sky(h)).query(sky(h),k=2)[0][:,1]<=2*np.sin(np.deg2rad(3/3600)/2))
    h["novel"]=~h[["protected","prior","nuclear_overlap","ambiguous"]].any(axis=1)
    return h

def run():
    hist=pd.read_csv(F/"cohort.csv",index_col="object_id")
    hist["aliases"]=hist.index+"|"+hist.parent
    nuc=pd.read_csv(F/"nuclear.csv",index_col="object_id").query("included and ok_force").copy()
    nuc["aliases"]=nuc.index+"|"+nuc.parent
    # For YSE count only explicit spectroscopic labels. X and Y are the two ZTF filters.
    obs=[]
    with tarfile.open(check("yse_dr1_zenodo.tar.gz","118c0f3cf86e214569836601e1acf0c8")) as archive:
        for item in archive:
            if not item.name.endswith(".snana.dat") or not item.isfile():
                continue
            lines=archive.extractfile(item).read().decode().splitlines()
            t={k:v.strip() for k,v in (l.split(":",1) for l in lines if ":" in l)}
            if t.get("SPEC_CLASS") not in TARGETS:
                continue
            v=[l.split() for l in lines if l.startswith("OBS:") and l.split()[2] in ("X","Y")]
            a=np.array([[float(r[1]),int(r[2]=="Y"),float(r[4]),float(r[5])] for r in v
                        if float(r[5])>0 and int(r[-1],0)==0],float).reshape(-1,4)
            obs.append(dict(object_id=t["SNID"],parent=t["SNID"],subtype=t["SPEC_CLASS"],
                ra=float(t["RA"].split()[0]),dec=float(t["DECL"].split()[0]),
                usable=usable(a),visits=len(a),release="2022-11-14"))
    yt=audit(pd.DataFrame(obs).set_index("object_id"),hist,nuc)
    yt.to_csv(O/"yse_screen.csv")
    print("YSE",yt.groupby("subtype")[["novel","protected","prior","usable"]].sum())
    meta=pd.read_csv(I/"identity_records.csv.gz")
    spec=pd.read_csv(I/"dataset_spec_pruned.csv",index_col="NAME")
    cats=meta[meta.source.eq("BTS")].drop_duplicates("object_id").set_index("object_id")
    lines=check("Hinds_ea_25.dat","4b170acea6937976023fc1ac486aaea2").read_text().splitlines()
    rows=[]
    arrays=[]
    with ZipFile(check("Hinds_25_lcs.zip","036aa5c1abb533bad8c25f19fa75ffcb")) as archive:
        for line in lines:
            if not line.startswith("ZTF") or line[24:27]!="IIb":
                continue
            oid=line[:12]
            name=line[13:23].strip()
            a=pd.read_csv(BytesIO(archive.read("Hinds_25_lcs/"+oid+"_BTS_fnu.csv")))
            a=a[a["flags"].eq(0) & a.fnu_microJy_unc.gt(0) & a.passband.isin(["ZTF_g","ZTF_r"])]
            u=np.column_stack([a.jd-2400000.5,a.passband.eq("ZTF_r"),a.fnu_microJy,a.fnu_microJy_unc])
            u=np.unique(u[np.isfinite(u).all(axis=1)],axis=0)
            if len(u):
                peak=u[np.argmax(u[:,2]/u[:,3]),0]
                u=u[(u[:,0]>=peak-120)&(u[:,0]<=peak+90)]
            arrays.append(summarize(u,0.))
            ra,dec=np.nan,np.nan
            bts=spp=""
            if oid in cats.index:
                b=cats.loc[oid]
                ra,dec,bts=b.ra,b.dec,b.subtype
            if oid in spec.index:
                s=spec.loc[oid]
                if not np.isfinite(ra):
                    ra,dec=s.RA,s.DEC
                spp=s.CLASS
            rows.append(dict(object_id=oid,parent=name,ra=ra,dec=dec,subtype="SN IIb",BTS=bts,
                Superphot=spp,confirmed=spp=="SN IIb" and bts in ("SN IIb",""),visits=len(u),
                usable=usable(u),release="2025-04-16"))
    t=pd.DataFrame(rows).set_index("object_id")
    valid=t[["ra","dec"]].notna().all(axis=1)
    t=t.join(audit(t.loc[valid],hist,nuc)[["protected","prior","ambiguous","nuclear_overlap","novel"]])
    t["admissible"]=t.confirmed & t.usable & t.novel.eq(True)
    # Hard negatives only. A forced head trained on a different selection is diagnostic.
    test=t.confirmed & t.usable & t.nuclear_overlap.eq(False) & t.protected.eq(False) & t.ambiguous.eq(False)
    model=joblib.load(O/"nuclear_forced.joblib")
    if test.any():
        p=model.predict(dict(force=np.stack(arrays)),np.flatnonzero(test))
        t.loc[test,"p_Ibc"]=p[:,2]
        t.loc[test,"forced_call"]=np.array(CL)[decisions(p,model.cut)]
    t.to_csv(O/"IIb_screen.csv")
    print("IIb",len(t),"confirmed",sum(t.confirmed),"new",t.index[t.admissible].tolist(),
          "external negatives",sum(test),"false positives",sum(t.forced_call=="Ibc") if test.any() else None)
    ns=nuc[nuc.subtype.isin(TARGETS)].copy()
    ns["spec"]=spec.CLASS.reindex(ns.index)
    ns["bts"]=cats.subtype.reindex(ns.index)
    ns["catalog_match"]=(ns.spec==ns.subtype)|(ns.bts==ns.subtype)
    ns["disagree"]=(ns.spec.notna()&ns.spec.ne(ns.subtype))|(ns.bts.notna()&ns.bts.ne(ns.subtype))
    evidence=pd.read_csv(I.parent/"confirmations.csv",index_col="object_id")
    for oid,row in evidence.iterrows():
        rec=ns.loc[oid] if oid in ns.index else t.loc[oid]
        ident=rec.TNS_Name if oid in ns.index else rec.parent
        assert row.parent==ident and rec.subtype==row.subtype
        if pd.notna(row.ra):
            assert 3600*np.hypot(row.ra-rec.ra,row.dec-rec.dec)<=3
    ns["registry_match"]=ns.index.isin(evidence.index)
    ns["confirmed_new"]=ns.new_parent & (ns.catalog_match|ns.registry_match) & ~ns.disagree
    ns.to_csv(O/"nuclear_screen.csv")
    print(ns.groupby("subtype")[["new_parent","catalog_match","disagree","confirmed_new"]].sum())
if __name__=="__main__":
    run()
