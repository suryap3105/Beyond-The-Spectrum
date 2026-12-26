"""Pre-outcome search of OSC and a literature roster. Keep source categories distinct."""
from base4 import *

def rows():
    raw=gzip.decompress((P/"catalog.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest()=="80a35c86cd2b4876463e21ead067ea9b5ed7f0e24211cd016af681146dcba23e"
    data=json.loads(raw)
    assert len(data)==72145
    with tarfile.open(P/"early_ib.tar.gz") as f:
        s=f.extractfile("sources.tex").read().decode(errors="replace")
    young={}
    for line in s.splitlines():
        if line.count("&")==5 and re.match(r"SN 20\d\d[a-z]+.*&",line):
            name,kind,z,n,*rest=[k.strip() for k in line.split("&")]
            if n.isdigit() and len(rest)==2 and "Ib" in kind:
                young[name.split("\\")[0].replace(" ","")]=(kind.split("\\")[0],int(n))
    assert len(young)==8,young
    feed=[]
    for s in data:
        types=set(values(s,"claimedtype"))
        oid=s["name"]
        if not (types&{"Ib","Ibn","Ib/c","Ibc"} or oid in young):continue
        if "Ib" in types:role="Ib" if types=={"Ib"} else "conflicting_Ib"
        elif "Ibn" in types:role="Ibn"
        elif "Ib/c" in types or "Ibc" in types:role="broad"
        else:role="other"
        try:
            ra,dec=angle(values(s,"ra")[0],True),angle(values(s,"dec")[0])
            if not 0<=ra<360 or not -90<=dec<=90:raise ValueError()
        except (ValueError,IndexError):ra=dec=np.nan
        count=lambda k:int(s.get(k,"0").split(",")[0])
        feed.append(dict(oid=oid,alias="|".join(values(s,"alias")),source="OSC",ra=ra,dec=dec,category=role,
            types="|".join(sorted(types)),photo_hint=count("photolink"),spectra_hint=count("spectralink"),
            host="|".join(values(s,"host")),citations=s.get("references","")))
    seen={s["oid"] for s in feed}
    for oid in sorted(set(young)-seen):
        feed.append(dict(oid=oid,alias="",source="young_Ib",ra=np.nan,dec=np.nan,category="Ib_paper",
                         types="",photo_hint=0,spectra_hint=0,host="",citations="2409.04522"))
    for s in feed:
        s["paper_type"],s["paper_spectra"]=young.get(s["oid"],("",0))
    return pd.DataFrame(feed)

def run(dest):
    check()
    d=rows()
    coords=d.ra.notna() & d.dec.notna()
    loc=np.flatnonzero(coords)
    points=previous.xyz(d.ra[coords],d.dec[coords])
    matches=[set() for r in range(len(d))]
    aliases={}
    for i,r in enumerate(d.itertuples()):
        for key in keys(r.oid,r.alias):aliases.setdefault(key,set()).add(i)
    edges=[]
    def match(label,ident,x,y):
        hits=set()
        for row in ident:
            for name in keys(*row):hits.update(aliases.get(name,()))
        valid=(x>=0)&(x<360)&(abs(y)<=90)
        near={}
        if valid.any():
            arc=previous.dist(cKDTree(previous.xyz(x[valid],y[valid])).query(points)[0])
            near={loc[i]:v for i,v in enumerate(arc) if v<=10}
        for i in sorted(hits|set(near)):
            edges.append(dict(index=i,oid=d.oid.iat[i],registry=label,name=i in hits,offset_arcsec=near.get(i)))
            matches[i].add(label)
    for name,h in jsonfile(B/"identity/registry_hashes.json").items():
        assert sha(R/name)==h
        match(name,*previous.load_prior(R/name))
    for file in [B/"ledger/exclusions.csv.gz",A/"identity/exclusions.csv",ONE/"intake/sdss_screen.csv"]:
        match(file.relative_to(R).as_posix(),*previous.load_prior(file))
    for name,h in jsonfile(B/"ledger/counts.json")["additional_rosters"].items():
        assert sha(R/name)==h
        r=pd.read_csv(R/name,dtype=str,keep_default_na=False,usecols=lambda c:c in "candidate parent alias_list oid object_id ZTFID".split())
        match(name,r.to_numpy(),np.full(len(r),np.nan),np.full(len(r),np.nan))
    peer={i for group in aliases.values() if len(group)>1 for i in group}
    peer.update(loc[previous.dist(cKDTree(points).query(points,k=2)[0][:,1])<=10])
    d["peer"]=[i in peer for i in range(len(d))]
    d["registry_hits"]=[len(v) for v in matches]
    d["status"]=np.select([d.registry_hits.gt(0),~coords,d.peer],["prior_hold","position_missing","peer_hold"],default="name_sky_clear")
    d["fetch"]=d.category.eq("Ib") & d.status.eq("name_sky_clear") & d.photo_hint.ge(5) & d.spectra_hint.ge(1)
    d["eligible"]=False
    dest.mkdir()
    write(dest/"screen.csv",d)
    write(dest/"matches.csv.gz",edges)
    write(dest/"literature.csv",d[d.paper_spectra.gt(0)])
    print(pd.crosstab(d.category,d.status).to_string())
    print(d[d.fetch|d.paper_spectra.gt(0)][["oid","status","photo_hint","spectra_hint","paper_type"]].to_string(index=False))

if __name__=="__main__":run(Path(sys.argv[1]))
