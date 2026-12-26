"""Strict historical discovery and spectrum join, outside qualification."""
from intake import *
import collections
PAPER="https://portal.nersc.gov/project/dessn/SDSS/dataRelease/"
NAMES=["sdsssn_master.dat2","spectroscopy_table.txt","SMP_Data.tar.gz"]


def catalogue():
    src=SRC/NAMES[0]
    spec=collections.defaultdict(set)
    for line in (SRC/NAMES[1]).read_text().splitlines():
        if line[:5].strip().isdigit():
            spec[int(line[:5])].add(line[47:59].strip())
    rows=[]
    with src.open() as f:
        hdr=next(f).split()
        for l in f:
            s=l.split()
            if s[5] not in {"SNIa","SNII","SNIb","SNIc"}:continue
            i=int(s[0])
            oid="SDSS"+str(i)
            name="" if s[4]=="\\N" else "SN"+s[4]
            kind=s[5][2:]
            family="Ibc" if kind in ("Ib","Ic") else kind
            host=s[hdr.index("objIDHost")]
            block=oid if host in ("\\N","0","-1") else host
            observed=spec[i]-{"Gal","None"}
            target={"Ia":{"Ia","Ia-pec"},"II":{"II","IIn","IIb"}}.get(kind,{kind})
            approved=bool(int(s[9])>0 and observed and observed<=target)
            subtype="peculiar_Ia" if "Ia-pec" in observed and kind=="Ia" else kind
            epoch=float(s[7])
            year=pd.Timestamp("1858-11-17")+pd.Timedelta(days=epoch)
            rows.append(dict(cid=i,oid=oid,aliases=name,ra=float(s[1])%360,dec=float(s[2]),
                             block=block,subtype=subtype,family=family,epoch=epoch,
                             era=year.year if epoch>0 else int(name[2:6]),
                             spectroscopy="|".join(sorted(observed)),confirmed=approved))
    d=pd.DataFrame(rows)
    insist(len(d)==585 and d.cid.is_unique and d.era.isin([2005,2006,2007]).all(),"Unexpected historical frame")
    return d


def review(d):
    verify(__import__("json").loads((HERE.parent/"v10_n8_qualification_101/evidence/identity_inputs.json").read_text()))
    old=archive()
    prior=pd.read_csv(HERE/"intake/screen.csv",usecols=["oid","ra","dec"])
    names=set(prior.oid.map(norm))
    for row in old.itertuples():names.update(identity_keys(row))
    combined=pd.concat([old[["ra","dec"]],prior[["ra","dec"]]],ignore_index=True)
    combined=combined[combined.ra.between(0,360)&combined.dec.between(-90,90)]
    xyz=sky(d)
    d["prior_name"]=[any(norm(key) in names for key in [r.oid,r.aliases,"SDSS-SN"+str(r.cid),
                       "SDSS"+str(r.cid).zfill(6),str(r.cid)] if key) for r in d.itertuples()]
    d["prior_arcsec"]=np.rad2deg(2*np.arcsin(cKDTree(sky(combined)).query(xyz)[0]/2))*3600
    d["peer_arcsec"]=np.rad2deg(2*np.arcsin(cKDTree(xyz).query(xyz,k=2)[0][:,1]/2))*3600
    d["status"]=np.select([d.prior_name,d.prior_arcsec<=3,d.peer_arcsec<=3,~d.confirmed],
                          ["prior_id","prior_sky","peer_sky","spectroscopy_review"],default="development_only")
    return d


def read_visits(d):
    accepted=d.loc[d.status=="development_only"].set_index("cid").to_dict("index")
    rows=[]
    with tarfile.open(SRC/NAMES[2]) as t:
        for member in t:
            match=re.fullmatch(r"SMP_Data/SMP_(\d{6})\.dat",member.name)
            if not match or int(match[1]) not in accepted:continue
            meta=accepted[int(match[1])]
            insist(member.isfile() and member.size<1e6,"Unexpected SMP member")
            start=(pd.Timestamp(str(meta["era"])+"-07-01")-pd.Timestamp("1858-11-17")).days
            for j,line in enumerate(t.extractfile(member)):
                if line.startswith(b"#") or not line.strip():continue
                v=line.split()
                flag,mjd,band=int(v[0]),float(v[1]),int(v[2])
                if flag not in (0,32) or band not in (1,2) or not start<=mjd<start+184:continue
                flux,err,gal=[float(v[k]) for k in (7,8,10)]
                if err<=0 or gal<0 or not np.isfinite([flux,err,gal]).all():continue
                noise=np.hypot(err,gal)
                factor=10**(.4*(27.5-23.9))
                rows.append(dict(oid=meta["oid"],mjd=mjd,band="gr"[band-1],flux=factor*flux,
                       sigma=factor*noise,detected=int(flux>=3*noise),survey="SDSS-II",flag=flag,
                       visit_id=str(match[1])+"-"+str(j)))
    v=pd.DataFrame(rows).sort_values(["oid","mjd"])
    first=v[v.detected.eq(1)].groupby("oid").mjd.min()
    v["day"]=v.mjd-v.oid.map(first)
    d.loc[d.status.eq("development_only")&~d.oid.isin(first.index),"status"]="no_trigger"
    return v[v.day.between(0,90)]


if __name__=="__main__":
    d=review(catalogue())
    v=read_visits(d)
    print(pd.crosstab(d.subtype,d.status))
    print(pd.crosstab(d[d.status.eq("development_only")].era,d.family))
    print(len(v),v.oid.nunique(),v.detected.sum())
    folder=HERE/"intake"
    csv(folder/"sdss_screen.csv",d)
    csv(folder/"sdss_visits.csv",v)
    dump(folder/"sdss_inputs.json",{k:dict(url=PAPER+k,sha256=sha(SRC/k)) for k in NAMES})
