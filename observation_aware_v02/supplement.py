"""Screen the public LOSS 70-object sample against the frozen roster and primary intake."""
import tarfile
from screen import *


def catalogue():
    with tarfile.open(RAW/"loss2022.tgz") as t:
        member=t.getmember("Zheng_Ibc_lc_release_mnras_v7.tex")
        assert member.isfile() and member.size<500000
        txt=t.extractfile(member).read().decode("latin1")
    sample=txt.split(r"\tablecaption{SESN sample}",1)[1].split(r"\startdata",1)[1].split(r"\enddata",1)[0]
    records=[]
    types={}
    for line in sample.splitlines():
        if "&" not in line or line.lstrip().startswith("%"):continue
        name,kind,ra,dec,date,host=[v.strip().replace("$","") for v in line.split("&")[:6]]
        oid="SN"+name if name.startswith("20") else name
        records.append(dict(source="LOSS",oid=oid,alias=name,epoch=date,host_id=host,ra=ra,dec=dec))
        types[oid]=kind
    raw=pd.DataFrame(records)
    raw.ra=sexa(raw.ra,True)
    raw.dec=sexa(raw.dec)
    raw.epoch=(pd.to_datetime(raw.epoch)-pd.Timestamp("1858-11-17")).dt.days
    assert len(raw)==70 and raw.oid.is_unique and raw.epoch.lt(STOP).all()
    return raw,types


def process(out):
    data,types=catalogue()
    frame,stats,edges,hashes=screen(data)
    expected=json.loads((D/"identity/registry_hashes.json").read_text())
    assert hashes==expected
    earlier=pd.read_csv(D/"identity/identities.csv",keep_default_na=False)
    existing=set()
    for row in earlier.itertuples():existing.update(names(row.oid,row.alias))
    tree=cKDTree(xyz(earlier.ra,earlier.dec))
    frame["cross_position"]=dist(tree.query(xyz(frame.ra,frame.dec))[0])
    frame["cross_id"]=[bool(names(r.oid,r.alias)&existing) for r in frame.itertuples()]
    frame.loc[frame.status.eq("screen_clear")&(frame.cross_id|frame.cross_position.le(3)),"status"]="primary_screen_overlap"
    frame["source_type"]=frame.oid.map(types)
    frame["training_approved"]=False
    frame["qualification_eligible"]=False
    out.mkdir()
    save(out/"loss.csv",frame)
    save(out/"loss_matches.csv",edges)
    save(out/"loss_coverage.csv",stats)
    combined=pd.concat([pd.read_csv(D/"identity/exclusions.csv",keep_default_na=False),
          frame.assign(parent=frame.oid,aliases=frame.alias)[["oid","parent","aliases","host_id","ra","dec"]]],ignore_index=True)
    save(out/"all_exclusions.csv",combined)
    print(pd.crosstab(frame.source_type,frame.status).to_string())
    print(frame.loc[frame.status.eq("screen_clear"),["oid","source_type"]].to_string(index=False))


if __name__=="__main__":process(Path(sys.argv[1]))
