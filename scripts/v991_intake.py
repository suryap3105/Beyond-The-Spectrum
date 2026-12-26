"""Rebuild newly acquired historical inputs outside the frozen V9.9 banks."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v8_inputs import coordinates, dust
from v98_curves import detections, qualify
from v98_posterior import fit_curve
from v98_protocol import sha
from v99_fusion import raw_physics, posterior_record
from v99_heads import Data
from v99_study import data
from v99_temporal_split import schedule
from v991_common import OUT, write
from v991_fit import ARMS, ControlledRouted, evaluate
from v991_identity import excluded


def observations(r):
    path = Path(r.raw_path)
    if sha(path) != r.raw_sha256:
        raise ValueError("Acquired raw digest mismatch")
    raw = path.read_bytes()
    records = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    a = detections(records, r.ra, r.dec)
    return qualify(a[(a[:,0]>=r.epoch-120) & (a[:,0]<=r.epoch+180)])


def extended():
    D = data()
    intake = OUT/"acquisition/qualified.csv"
    new = pd.read_csv(intake).query("Q_D").set_index("object_id")
    if new.empty:
        return D
    if (set(new.index) & set(D.h.index) or set(new.parent) & set(D.h.parent)
            or not new.parent.is_unique or excluded(new).any()):
        raise ValueError("New physical identity overlaps historical roles")
    new["MWEBV"] = dust(coordinates(new))
    new = new.assign(sample="acquired", truth="Ibc", Q_U=True, forced=0)
    records, posterior, meta, audit = [], [], [], []
    for oid, row in new.iterrows():
        curve, qualified = observations(row)
        if not qualified or len(curve)!=row.visits or not np.isclose(curve[:,0].max(),row.available_mjd,rtol=0,atol=1e-8):
            raise ValueError("Raw acquisition qualification mismatch")
        peak = curve[curve[:,2].argmax(), 0]
        new.loc[oid, ["n","n_g","n_r","peak_mag","peak_snr","pre_span","post_span"]] = [
            len(curve), (curve[:,1]==0).sum(), (curve[:,1]==1).sum(),
            27.5-2.5*np.log10(curve[:,2].max()), np.max(curve[:,2]/curve[:,3]),
            peak-curve[:,0].min(),curve[:,0].max()-peak]
        inputs = raw_physics(oid,row,curve,np.empty((0,6)),D.bank["legacy_columns"])
        post, info = posterior_record(fit_curve(oid,curve,row.MWEBV))
        records.append(inputs)
        posterior.append(post)
        meta.append(info)
        audit.append(dict(object_id=oid,parent=row.parent,raw_sha256=row.raw_sha256,
            visits=len(curve),posterior_supported=np.isfinite(post[0,0]),available_mjd=row.available_mjd))
    write(pd.DataFrame(audit), "acquisition/raw_verification.csv")
    h = pd.concat([D.h,new[D.h.columns]])
    bank = {key: np.concatenate([D.bank[key],np.stack([r[key] for r in records])])
            for key in records[0]}
    bank.update(ids=h.index.to_numpy(str),legacy_columns=D.bank["legacy_columns"])
    return Data(h,bank,np.concatenate([D.post,posterior]),np.concatenate([D.meta,meta]))


def train_acquired():
    D = extended()
    for b in schedule(D.h)[:8]:
        name = "D2"
        model = ControlledRouted().fit_arm(D,b,ARMS[name])
        write(evaluate(model,D,b,name), f"trials/{b['fold']}_D2_acquired.csv.gz")
        write(pd.concat([m.audit for m in model.models.values()]),
              f"weights/{b['fold']}_D2_acquired.csv.gz")
        write(pd.DataFrame([dict(route=route, **dict(zip(("Ia","II","Ibc"),m.prior)))
                            for route,m in model.models.items()]), f"priors/{b['fold']}_D2_acquired.csv")


if __name__ == "__main__":
    train_acquired()
