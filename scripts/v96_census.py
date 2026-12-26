"""Cross-index historical parents and survey releases before extracting training rows."""
import re
import tarfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from v8_fetch import family

OUT = Path("results/phase_v96")
RAW = Path("data/phase_v96")
PS1 = Path("results/phase_v95")
MDS = Path("data/plasticc/ps1_mds.zip")
YSE = Path("data/plasticc/yse_dr1.tar.gz")
ATLAS = RAW / "ATLAS100_catalog.csv"
SUPER = Path("data/phase_v8/dataset_spec_pruned.csv")
BTS = Path("data/phase_v8/bts_until_2023.csv")
ZIP = {"method": "gzip", "mtime": 0}
BAD = {"", "nan", "none", "null", "unknown", "na", "n/a", "-", "-9", "-99", "0"}


def aliases(*fields):
    keys = set()
    for field in fields:
        for name in re.split(r"[|,;]", str(field)):
            name = name.strip().lower()
            if name in BAD:
                continue
            key = re.sub(r"[^a-z0-9]", "", name)
            key = re.sub(r"^(?:sn|at)(?=(?:19|20)\d\d[a-z])", "", key)
            if key and not key.isdigit():
                keys.add(key)
    return keys


def hdr(blob):
    return dict(line.split(": ", 1) for line in blob.decode("latin1").partition("OBS:")[0]
                .splitlines() if ": " in line and not line.startswith("#"))


def sexagesimal(value):
    parts = str(value).strip().lstrip("+-").split(":")
    if len(parts) != 3:
        return np.nan
    a, b, c = map(float, parts)
    return (-1 if str(value).strip().startswith("-") else 1) * (a + b / 60 + c / 3600)


def records():
    rows = []
    def add(source, oid, ra=np.nan, dec=np.nan, other="", label="", subtype="",
            role="", discovery=np.nan, provenance="", outside=False, event_epoch=np.nan):
        rows.append(dict(source=source, object_id=str(oid), ra=ra, dec=dec,
                         aliases="|".join(sorted(aliases(oid, other))), family=label,
                         subtype=subtype, role=role, discovery_mjd=discovery, event_epoch_mjd=event_epoch,
                         label_source=provenance, outside=outside))

    screen = pd.read_csv("results/phase_v6/yse_screen.csv.gz").set_index("object_id")
    set_members = set(screen.source_member)
    with tarfile.open(YSE) as archive:
        for item in archive:
            if item.name not in set_members:
                continue
            h = hdr(archive.extractfile(item).read())
            oid = h["SNID"].strip()
            row = screen.loc[oid]
            truth = row.truth if row.truth in ("Ia", "II", "Ibc") else ""
            add("YSE", oid, row.ra, row.dec, h.get("otherID", "") + "|" + h.get("IAUC", ""),
                truth, row.subtype, "YSE " + row.role, provenance="DR1 SPEC_CLASS" if truth else "",
                outside=row.truth == "Other",event_epoch=float(h["SEARCH_PEAKMJD"].split()[0]))
    mds = pd.read_csv("results/phase_v91/mds_intake.csv").set_index("object_id")
    with ZipFile(MDS) as archive:
        for member in archive.namelist():
            if not (member.startswith("ps1_sne_zenodo/") and member.endswith(".snana.dat")):
                continue
            h = hdr(archive.read(member))
            oid = h["SNID"].strip()
            spec = mds.at[oid, "spectroscopic"] if oid in mds.index else ""
            add("MDS", oid, float(h["RA"].split()[0]), float(h["DECL"].split()[0]),
                h.get("IAUC", ""), family(spec), spec, provenance="spectroscopic Table 4" if spec else "",
                outside=bool(spec and not family(spec)),event_epoch=float(h["SEARCH_PEAKMJD"].split()[0]))
    for r in pd.read_csv(SUPER).to_dict("records"):
        sub = str(r["CLASS"])
        add("Superphot+", r["NAME"], r["RA"], r["DEC"], label=family(sub), subtype=sub,
            provenance="pruned spectroscopic roster", outside=not family(sub))
    for r in pd.read_csv(BTS).to_dict("records"):
        sub = str(r["type"])
        add("BTS", r["ZTFID"], 15 * sexagesimal(r["RA"]), sexagesimal(r["Dec"]), r["IAUID"],
            family(sub), sub, provenance="BTS reported type",
            outside=sub.lower() not in BAD | {"-", "sn", "unclassified"} and not family(sub),
            event_epoch=pd.to_numeric(r["peakt"],errors="coerce")+57999.5)
    for r in pd.read_csv(ATLAS).to_dict("records"):
        sub, flag = str(r["Spectral Type"]), r["Spectral Type Source"]
        verified = flag == 1
        add("ATLAS100", r["TNS Name"], r["RA (degrees)"], r["Dec (degrees)"],
            str(r["ATLAS Name"]) + "|" + str(r["TNS Discovery Name"]), family(sub) if verified else "",
            sub, discovery=r["TNS Discovery MJD"], provenance=f"ATLAS spectral type source {flag}",
            outside=verified and sub.lower() not in BAD and not family(sub),event_epoch=r["ATLAS Peak MJD"])
    for r in pd.read_csv("results/phase_v8/intake_before_photometry.csv").itertuples():
        role = "historical reserves and controls" if r.role=="reserve" else "historical ZTF training"
        add("V8 preregistered intake", r.NAME, r.RA, r.DEC, role=role)

    files = {
        "phase95 native": ["results/phase_v95/PS1_hosts.csv"],
        "phase95 real": ["results/phase_v95/strict_support/real_hosts.csv"],
        "template ancestry": ["results/phase_v95/strict_support/synthetic_hosts.csv",
                              "results/phase_v92/spectral_intake.csv", "data/phase_v92/template_coordinates.csv"],
        "historical BVri and controls": [
            "runs/peak_transfer/cfa_hosts.csv", "runs/peak_transfer/csp_hosts.csv",
            "runs/peak_transfer/external_hosts.csv", "runs/peak_transfer/audit_hosts.csv",
            "runs/peak_transfer/host_sensitivity/external_hosts.csv", "runs/sparse_ii/external_hosts.csv",
            "runs/fourband/csp_hosts.csv", "results/phase_v5/broad_intake.csv",
            "data/das2024_peak_truth.csv", "results/phase_pilot/published_broad_roster.csv"],
        "historical ZTF training": ["results/phase_v8/train_ztf_hosts.csv"],
        "historical reserves and controls": [
            "results/phase_v8/reserve_ztf_hosts.csv", "results/phase_v9/archive_intake.csv",
            "results/phase_v9/sparse_hosts.csv", "results/phase_v91/control_hosts.csv",
            "results/phase_v91/reserve_hosts.csv", "results/phase_v91/ibn_hosts.csv",
            "results/phase_v92/independent_screen.csv", "results/phase_v92/external_hosts.csv",
            "results/phase_v93/all_archive_hosts.csv", "results/phase_v93/ptf_full/catalogue.csv",
            "results/phase_v94/archive_2mrs/hosts.csv", "results/phase_v95/archive_hosts.csv"],
        "historical SDSS or DES": ["runs/des_rules/des_metadata.csv","runs/des_rules/dev_metadata.csv"],
        "historical MDS": ["results/telescope_families/mds_truth.csv"],
        "early YSE evaluation": ["results/wide_field/yse_manifest.csv.gz", "results/telescope_families/yse_truth.csv"],
    }
    for role, paths in files.items():
        for path in paths:
            for r in pd.read_csv(path).to_dict("records"):
                oid = next(str(r[k]) for k in ("object_id", "IAU_name", "id", "source") if k in r)
                al = [str(r[k]) for k in ("parent", "aliases", "iau", "IAUID", "alias", "main_id",
                                           "survey_id", "BTS_ID") if k in r]
                if role in ("historical BVri and controls", "historical SDSS or DES"):
                    al.append(str(r.get("source", "")) if "object_id" in r and "IAU_name" not in r else "")
                add(path, oid, r.get("ra", np.nan), r.get("dec", np.nan), "|".join(al), role=role)
    # Preserve aliases resolved through the multi-publication literature intake.
    lit = pd.read_csv("results/phase_v95/literature_parents.csv")
    for r in lit.itertuples():
        add("literature index", r.object_id, r.ra, r.dec, r.aliases)
    for r in pd.read_csv("results/phase_v95/literature_aliases.csv").dropna(subset=["object_id"]).itertuples():
        add("literature aliases", r.object_id, other=r.designation)
    return pd.DataFrame(rows)


def resolve(d):
    """Connected components of positional and alias candidates, with conflict quarantine."""
    d = d.reset_index(drop=True).copy()
    first, edges = {}, []
    for i, raw in enumerate(d.aliases):
        for k in aliases(raw):
            if k in first:
                edges.append((i, first[k]))
            else:
                first[k] = i
    coords = d[["ra","dec"]].apply(pd.to_numeric, errors="coerce")
    good = coords.ra.between(0, 360) & coords.dec.between(-90, 90)
    ix = np.flatnonzero(good)
    a, b = np.radians(coords.loc[good].to_numpy()).T
    xyz = np.column_stack([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
    chord = 2*np.sin(np.radians(3/3600)/2)
    pairs = cKDTree(xyz).query_pairs(chord, output_type="ndarray")
    edges.extend(ix[pairs].tolist())
    rr, cc = np.array(edges, dtype=int).reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(d), len(d)))
    _, d["group"] = connected_components(graph, directed=False)
    all_xyz = np.full((len(d),3), np.nan)
    all_xyz[ix] = xyz
    master = []
    for _, g in d.groupby("group", sort=False):
        ids = set(k for raw in g.aliases for k in raw.split("|") if k)
        key = sorted(ids, key=lambda k:(not bool(re.fullmatch(r"(?:19|20)\d{2}[a-z]+", k)), k))
        parent = key[0] if key else "unresolved-" + str(g.index[0])
        physical = g[g.source.isin(["YSE","MDS","ATLAS100","BTS","Superphot+"])]
        reasons = []
        if physical.source.duplicated().any():
            reasons.append("multiple rows in one release")
        positions = all_xyz[g.index]
        positions = positions[np.isfinite(positions).all(1)]
        if len(positions) > 1 and any(np.linalg.norm(positions[i+1:] - q, axis=1).max() > chord
                                      for i,q in enumerate(positions[:-1])):
            reasons.append("positions span over 3 arcsec")
        dates = g.discovery_mjd.dropna()
        if len(dates) and dates.max() - dates.min() > 365:
            reasons.append("inconsistent discovery dates")
        epochs = pd.Series(np.r_[dates.to_numpy(float),g.event_epoch_mjd.to_numpy(float)]).dropna()
        epochs = epochs[epochs.between(40000,65000)]
        if len(epochs) and epochs.max()-epochs.min()>365:
            reasons.append("incompatible observed event epochs")
        years = {int(k[:4]) for k in ids if re.fullmatch(r"(?:19|20)\d{2}[a-z]+", k)}
        if len(years) > 1:
            reasons.append("inconsistent IAU designation years")
        if len(dates) and years:
            discovery_year = (pd.Timestamp("1858-11-17") + pd.Timedelta(days=float(dates.min()))).year
            if min(abs(discovery_year-y) for y in years)>1:
                reasons.append("discovery epoch and designation disagree")
        families = set(g.family.dropna()) - {""}
        if len(families) > 1 or (families and g.outside.any()):
            reasons.append("conflicting spectroscopic families")
        atlas = physical[physical.source.eq("ATLAS100")]
        if len(atlas) and families and any(family(s) and family(s) not in families for s in atlas.subtype):
            reasons.append("ATLAS adopted type disagrees")
        roles = set(g.role) - {""}
        sources = set(physical.source)
        previous = roles - {"YSE train", "YSE evaluation"}
        # The original YSE evaluation assignment, including unscored members, stays reserved.
        new = not reasons and not previous and "YSE evaluation" not in roles
        master.append(dict(group=g.group.iloc[0], parent=parent, roles="|".join(sorted(roles)),
                           releases="|".join(sorted(sources)), aliases="|".join(sorted(ids)),
                           family=next(iter(families)) if len(families)==1 and not reasons else "",
                           conflict="; ".join(reasons), new_training_candidate=new and bool(families),
                           archive_overlap=bool(previous or "YSE evaluation" in roles)))
    parents = pd.DataFrame(master)
    if not parents.parent.is_unique:
        raise ValueError("Unresolved parent key collision")
    return d.merge(parents[["group","parent"]],on="group").drop(columns="group"), parents.drop(columns="group")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, parents = resolve(records())
    d.to_csv(OUT/"identity_records.csv.gz", index=False, compression=ZIP)
    parents.to_csv(OUT/"parents.csv.gz", index=False, compression=ZIP)
    release = d[d.source.isin(["YSE","MDS","ATLAS100","BTS","Superphot+"])].merge(
        parents, on="parent", suffixes=("_record",""))
    stats = release.groupby("source").agg(records=("parent","size"), parent_groups=("parent","nunique"))
    for label, sel in {"conflicted":release.conflict.ne(""), "previous":release.archive_overlap,
                       "candidate":release.new_training_candidate,
                       "candidate_Ibc":release.new_training_candidate & release.family.eq("Ibc")}.items():
        stats[label] = release[sel].groupby("source").parent.nunique().reindex(stats.index,fill_value=0)
    stats.to_csv(OUT/"release_census.csv")
    print(stats.to_string(), flush=True)


if __name__ == "__main__":
    main()
