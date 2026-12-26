"""Shared, read-only cohort and split contract for PHASE V9.7."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from v96_census import OUT as OLD, PS1
from v96_specialists import CL
from v96_photometry import BANDS, RED

OUT = Path("results/phase_v97")
SEED = 9701
SYSTEM = {"YSE":"PS1", "ZTF":"ZTF", "ATLAS":"ATLAS"}
SOURCES = {"YSE":["ps1"], "ZTF":["ztf","bts_new"], "ATLAS":["atlas"]}
ZIP = dict(method="gzip", mtime=0, compresslevel=3)

def save(table, name):
    dest = OUT/name
    temp = dest.with_name(dest.name+".partial")
    table.to_csv(temp, index=False, compression=ZIP if name.endswith(".gz") else None)
    temp.replace(dest)

def dump(obj,name):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.item()),encoding="utf8")

def cohort():
    part = pd.read_csv(OLD/"transfer_partitions.csv").set_index("object_id")
    frames, observations = [], []
    for survey, sources in SOURCES.items():
        for name in sources:
            h = pd.read_csv(OLD/("ps1_partitions.csv" if name=="ps1" else name+"_hosts.csv")).set_index("object_id")
            use = part.index[(part.survey==survey) & part.index.isin(h.index)]
            frames.append(part.loc[use].join(h.loc[use,h.columns.difference(part.columns)]))
            path = PS1/"PS1_visits.csv.gz" if name=="ps1" else OLD/(name+"_visits.csv.gz")
            p = pd.read_csv(path)
            observations.append(p[p.object_id.isin(use)])
    h = pd.concat(frames)
    if not (h.index.is_unique and h.parent.is_unique and set(h.index)==set(part.index)):
        raise ValueError("Frozen cohort mismatch")
    return h, pd.concat(observations,ignore_index=True)

def splits(h):
    for survey, local in h.groupby("survey"):
        for fold in sorted(local.fold.unique()):
            tr = local[(local.role=="base") & (local.fold!=fold)]
            te = local[local.fold==fold]
            if set(tr.parent)&set(te.parent):
                raise ValueError("Parent leakage")
            yield survey, int(fold), tr, te

def need(name):
    if not (OUT/name).is_file():
        raise RuntimeError("Run prerequisite first: "+name)
