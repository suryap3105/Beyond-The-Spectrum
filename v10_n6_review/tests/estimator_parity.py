"""Read-only check that every uncorrected refit reproduces the archived N6 scores."""
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
here = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(here), str(here.parent/"v10_n6")]
import numpy as np
import pandas as pd
from finish import check_hashes
from features import ARCHIVE
from refit import fit_one

if not __debug__:
    raise RuntimeError("Assertions are required")
check_hashes(ARCHIVE.parent/"record.json")
check_hashes(ARCHIVE/"baseline.json")
source = here.parent/"v10_n4/results"
dev = pd.read_csv(source/"trajectories.csv.gz").query("arm=='full'").set_index("oid")
ext = pd.read_csv(source/"historical_features.csv.gz",index_col="oid")
order = pd.read_csv(ARCHIVE/"static_inputs.csv.gz",usecols=["oid"]).oid
data = pd.concat([dev,ext]).loc[order]
training = pd.read_csv(ARCHIVE/"training.csv")
scores = pd.read_csv(ARCHIVE/"scores.csv.gz")
assert len(scores)==20*3611
for seed,ref in scores.groupby("seed"):
    out,_,logs,_ = fit_one(data,seed)
    out["region"] = out.region.replace("NA",np.nan)
    pd.testing.assert_frame_equal(out[ref.columns],ref.reset_index(drop=True),rtol=1e-8,atol=1e-10)
    pd.testing.assert_frame_equal(pd.DataFrame(logs),training[training.seed.eq(seed)].reset_index(drop=True),
                                  check_dtype=False,check_exact=True)
    print("Matched scores and inner selections",seed,flush=True)
