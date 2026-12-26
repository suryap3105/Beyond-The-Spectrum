from common8 import *
from acquisition import prepare
if __name__=="__main__":
    assert not OUT.exists()
    baseline_check(full=True)
    OUT.mkdir(parents=True,exist_ok=False)
    prepare()
    files=[W/(n+".py") for n in ["common8","acquisition","baseline","inference","inventory","endpoints",
                                "bands","channels","transfer","start","test_n8","run"]]
    files.extend([W/"design.md",W/"event_acquisition_protocol.md",W/"baseline.sha256",
                  Y/"validation_parents.csv",A/"des_registry.csv",A/"des_visits.csv.gz"])
    dump(OUT/"analysis_lock.json",digests(files))
    print("Locked sources and acquisition plan. No real enrollment.",flush=True)
