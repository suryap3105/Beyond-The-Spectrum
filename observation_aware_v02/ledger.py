"""Conservative name-linked exclusion groups with source-specific positions preserved."""
from pathlib import Path
import sys
from screen import D, R, names, pd, save, dump, sha, np, dist, xyz
from resolve import OID


def build(out):
    union = pd.read_csv(D/"resolution/registry_exclusions.csv",keep_default_na=False)
    raw = pd.concat([pd.read_csv(D/p,keep_default_na=False) for p in
                     ("identity/screen.csv","resolution/resolved_identity.csv")], ignore_index=True)
    assert raw.oid.equals(union.oid) and raw.alias.equals(union.aliases)
    assert not union[["training_approved","qualification_eligible"]].any().any()
    linked = list(range(len(raw)))
    def root(i):
        while linked[i] != i:
            linked[i] = linked[linked[i]]
            i = linked[i]
        return i
    index = {}
    for i,row in enumerate(union.itertuples()):
        for key in sorted(names(row.oid,row.aliases)):
            a,b = root(i),root(index.setdefault(key,i))
            linked[max(a,b)] = min(a,b)
    group = np.array([root(i) for i in range(len(raw))])
    union["source"] = raw.source
    union["status"] = raw.status
    union["group_id"] = union.oid.to_numpy()[group]
    union["group_size"] = union.groupby("group_id").oid.transform("size")
    points = xyz(raw.ra,raw.dec)
    union["arcsec_from_first"] = dist(np.linalg.norm(points-points[group],axis=1))
    union["same_name_review"] = union.group_size.gt(1)
    union["role"] = "exclude"
    assert not union.loc[union.status.eq("screen_clear"),"same_name_review"].any()
    # Supplement the 38 main registry checks for both current candidate sources.
    extra = set()
    refs = {}
    for key in ["blind_screen","frame","events","draw","bts_check","counterparts"]:
        f = R/"v101_102e/results"/(key+".csv")
        cols = {"candidate","parent","alias_list","oid","object_id","ZTFID"}
        a = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=lambda c:c in cols)
        assert len(a.columns)
        for row in a.itertuples(index=False,name=None):
            extra.update(names(*row))
        refs[f.relative_to(R).as_posix()] = sha(f)
    clear = union.loc[union.status.eq("screen_clear")]
    hits = [r.oid for r in clear.itertuples() if names(r.oid,r.aliases)&extra]
    assert OID not in hits and not set(hits)&set(pd.read_csv(D/"bank/bts_candidates.csv").oid)
    union["additional_name_hit"] = union.oid.isin(hits)
    out.mkdir()
    save(out/"exclusions.csv.gz",union)
    save(out/"name_review.csv",union[union.same_name_review])
    dump(out/"counts.json",dict(rows=len(raw),name_groups=union.group_id.nunique(),
        unresolved_name_groups=union[union.same_name_review].group_id.nunique(),
        additional_rosters=refs,additional_hits=hits,training=0,qualification=0))
    print(len(raw),union.group_id.nunique(),len(hits),union.arcsec_from_first.max())


if __name__ == "__main__":
    build(Path(sys.argv[1]))
