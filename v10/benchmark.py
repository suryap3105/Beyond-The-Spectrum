"""Reproduce the original F0 and boundary head using the sealed physical parents."""
from pathlib import Path
import os
import sys
import json
import hashlib
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUTPUT = ROOT / "benchmark"
sys.path.insert(0, str(ROOT.parent / "scripts"))

# The original import creates a directory. Contain that side effect.
with TemporaryDirectory() as work:
    previous = Path.cwd()
    try:
        os.chdir(work)
        Path("results/phase_v97").mkdir(parents=True)
        from v99_heads import Data
        from v99_study import infer, calibration_for, prediction_frame
        from v991_fit import ControlledRouted, CONTROL
        from v99_temporal_split import schedule
        from v98_protocol import CL
    finally:
        os.chdir(previous)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_inputs():
    seal = INPUT / "forecast_seal.json"
    if sha(seal) != "b212cddb55ae4bf1cd03dd26297b2f0269df15a0df979f5729aee7116a7f3f8a":
        raise ValueError("Unexpected V9.9 forecast seal")
    entries = json.loads(seal.read_text())
    required = ["parents.csv", "physics.joblib", "posterior.joblib", "visits.joblib",
                "roles.csv.gz", "future.csv.gz", "identity.json", "model.joblib"]
    for name in required:
        digests = [v for k,v in entries.items() if Path(k.replace("\\","/")).name == name]
        if digests != [sha(INPUT / name)]:
            raise ValueError(f"Broken V9.9 seal for {name}")
    for name, digest in entries.items():
        normalized = Path(name.replace("\\","/"))
        if normalized.parts[0] == "scripts" and sha(ROOT.parent / normalized) != digest:
            raise ValueError("Original code changed: " + name)


def load():
    checked_inputs()
    h = pd.read_csv(INPUT / "parents.csv").set_index("object_id")
    bank = joblib.load(INPUT / "physics.joblib")
    post, meta = joblib.load(INPUT / "posterior.joblib")
    if not h.index.is_unique or not h.parent.is_unique or list(h.index) != list(bank["ids"]):
        raise ValueError("Parent alignment error")
    return Data(h,bank,post,meta)


def run():
    D = load()
    blocks = schedule(D.h)
    roles = pd.read_csv(INPUT / "roles.csv.gz")
    for block in blocks:
        for role in ("train","cal","threshold","test"):
            frozen = roles[(roles.fold==block["fold"]) & (roles.role==role)]
            if list(frozen.object_id) != list(D.h.index[block[role]]):
                raise ValueError("Changed historical role")
    future = np.flatnonzero(D.h["sample"].eq("future"))
    saved = pd.read_csv(INPUT / "future.csv.gz",float_precision="round_trip").set_index("object_id")
    cp = joblib.load(INPUT / "model.joblib")
    probs, decisions, routes = infer(cp["model"],D,future,cp["cal"],cp["threshold"])
    replay = prediction_frame(D.h,future,probs,decisions,routes).set_index("object_id")
    saved = saved.loc[replay.index]
    error = float(np.max(np.abs(saved[CL].values-replay[CL].values)))
    if error > 2e-6 or not (saved.decision==replay.decision).all():
        raise ValueError("V9.9 checkpoint replay failed")
    OUTPUT.mkdir(exist_ok=True)
    print("Checkpoint replay", len(future), error, flush=True)
    old = pd.read_csv(INPUT/"fixed_parent_forecasts.csv.gz").query("arm=='F0'").set_index("object_id")
    rows = []
    errors = []
    for b in blocks[4:]:
        print("Fitting original control",b["fold"],flush=True)
        model = ControlledRouted().fit_arm(D,b,CONTROL)
        te = b["test"] if b["fold"] < 8 else future
        for strength in (0.,.5):
            model.set_boundary(D,strength)
            cal, cut = calibration_for(model,D,b)
            p, d, r = infer(model,D,te,cal,cut)
            t = prediction_frame(D.h,te,p,d,r)
            if b["fold"]<8 and not strength:
                ref = old.loc[t.object_id]
                err = float(np.max(np.abs(ref[CL].values-t[CL].values)))
                errors.append(err)
                if err>1e-9 or list(ref.decision)!=list(t.decision):
                    raise ValueError(f"Original F0 mismatch {err}")
            t.loc[~t.S_m,CL] = np.nan
            rows.append(t.assign(arm="B0.50" if strength else "F0",fold=b["fold"],threshold=cut))
            if b["fold"]==8 and not strength:
                joblib.dump(dict(model=model,cal=cal,threshold=cut),OUTPUT/"F0.joblib",compress=2)
    pd.concat(rows).to_csv(OUTPUT/"controls.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    audit = dict(seal=sha(INPUT/"forecast_seal.json"), v99_parents=len(future),v99_max_error=error,
                 F0_historical=len(old), F0_max_error=max(errors), roles_verified=len(blocks))
    (OUTPUT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(audit,flush=True)


if __name__=="__main__":
    run()
