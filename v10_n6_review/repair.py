"""Run the isolated N6 correction. Outputs always go to a new directory."""
import os
import sys
from pathlib import Path
import shutil
import uuid
import warnings

if not __debug__:
    raise RuntimeError("Assertions are required")
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
if "N6_OUTPUT" in os.environ:
    raise RuntimeError("Unset N6_OUTPUT before starting the correction")
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v10_n6"))
import core6 as c


def main():
    archive = c.W/"results"
    assert c.O == archive
    dest = HERE/"runs"/uuid.uuid4().hex
    dest.mkdir(parents=True,exist_ok=False)
    print("New correction directory",dest,flush=True)
    import json
    for lock in (c.W/"record.json", archive/"baseline.json"):
        data = json.loads(lock.read_text())
        for key,checksum in data.get("files",data).items():
            assert c.sha(c.R/key)==checksum,key
    print("Record and baseline verified",flush=True)
    c.O = dest
    import refit
    import features
    c.lock("fit_protocol",[HERE/n for n in ("repair.py","features.py","refit.py","correction.md")] +
           [c.W/"record.json",archive/"baseline.json",archive/"fit_protocol.json",
            c.T/"visits.csv.gz", c.W/"core6.py", c.W/"tail6.py", c.W/"evaluate6.py"])
    for name in ["partitions.csv","dense_parents.csv","sample_indices.csv.gz","explanations.csv"]:
        shutil.copyfile(archive/name,dest/name)
    features.des_selection()
    saved, repaired = features.repaired_inputs()
    for name in ["fusion_transition_audit.csv","miss34.csv"]:
        q = c.table(archive/name)
        q["r_dm15"] = repaired.loc[q.index, "r_dm15"]
        if name == "miss34.csv":
            q.loc[q.missing_signal.eq("decline available") & q.r_dm15.isna(),"missing_signal"] = "no r decline at 15d"
        c.save(q.reset_index(),name)
    refit.repeat(saved, repaired)
    import evaluate6, uncertainty6, addon6, diagnose6, probe6
    warnings.filterwarnings("ignore",category=c.pd.errors.PerformanceWarning)
    for module in [evaluate6,uncertainty6,addon6,diagnose6,probe6]:
        assert module.O == dest
    evaluate6.prepare()
    evaluate6.evaluate()
    for stage in [uncertainty6,addon6,diagnose6,probe6]:
        print("Running",stage.__name__,flush=True)
        stage.run()
    print("Completed model rerun",dest,flush=True)


if __name__ == "__main__":
    main()
