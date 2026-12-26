"""Storage, common metrics and immutable input checks for the controlled study."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from report_ztf_v99 import measure
from v98_protocol import CL, jsonfile, sha
from v99_protocol import ROOT as OLD

OUT = Path(os.environ.get("PHASE_V991_OUTPUT", "results/phase_v991"))
PROTOCOL = Path("PHASE_ZTF_V991_PROTOCOL.md")
INPUT_DIGEST = "48b62cd5cb0a211f9d58b317b8537f2b895262cf570a0a5434e31a5ca56f636d"


def write(table, name, immutable=False):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
        table.to_csv(staged, index=False, compression=compression)
        if immutable and path.exists():
            if sha(staged) != sha(path):
                raise ValueError("Sealed study output differs: " + name)
            return
        staged.replace(path)


def bind_inputs():
    path = OLD / "deployment/input_seal.json"
    if sha(path) != INPUT_DIGEST:
        raise ValueError("Frozen input seal differs from b33bf4e")
    jsonfile(OUT / "protocol.json", dict(protocol_sha256=sha(PROTOCOL),
             frozen_input_sha256=INPUT_DIGEST, commit="b33bf4ee645569347bbca1a34a1ee83f708ae4fd"),
             immutable=True)


def partial_area(truth, score):
    x, y, _ = roc_curve(truth, score, drop_intermediate=False)
    inside = x <= .02
    # Keep all vertical segments at the cutoff. Interpolate along the next
    # tied-score segment if the cutoff falls between attainable points.
    return np.trapz(np.r_[y[inside], np.interp(.02, x, y)],
                    np.r_[x[inside], .02]) / .02


def measures(table):
    result = measure(table)
    result["pAUC02"] = partial_area(table.truth.eq("Ibc"), table.Ibc)
    return result


def check_roles(h, blocks):
    roles = pd.read_csv(OLD / "chronology/roles.csv.gz")
    if not h.index.is_unique or not h.parent.is_unique:
        raise ValueError("Duplicate physical identity")
    for block in blocks:
        seen = set()
        for role in ("train", "cal", "threshold", "test"):
            subset = h.iloc[block[role]]
            expected = roles[(roles.fold == block["fold"]) & (roles.role == role)]
            if list(subset.index) != list(expected.object_id) or seen.intersection(subset.parent):
                raise ValueError(f"Frozen role mismatch in {role}")
            seen.update(subset.parent)


def verify_frozen():
    import verify_ztf_v99 as verifier
    bind_inputs()
    # The historical verifier reads its original paths. Redirect all outputs.
    verifier.csv = lambda frame, name: write(frame, "frozen_replay/" + name)
    verifier.save_json = lambda name, value: jsonfile(OUT / "frozen_replay" / name, value)
    verifier.run()
    path = Path("results/phase_v98/forecast_sha256.json")
    for name, digest in json.loads(path.read_text()).items():
        if sha(name) != digest:
            raise ValueError("Frozen forecast mismatch: " + name)
