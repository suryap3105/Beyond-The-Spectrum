"""Versioned N8 closeout. No discovery stream, prospective ledger or model fitting."""
import os,sys,json,hashlib,platform
from pathlib import Path
if not __debug__:raise RuntimeError("Assertions required")
if any(os.environ.get(k) for k in ("N7_OUTPUT","N8_OUTPUT","N6_OUTPUT")):raise RuntimeError("Use recorded inputs only")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
N8=ROOT/"v10_n8"
BASE=ROOT/"v10_n7_baseline"
RES=N8/"results"
sys.path.insert(0,str(N8))
from common8 import sha,csv,dump,write,load,verify,digests,insist,pd,np,mdtable
from importlib.metadata import version
STATE=HERE/"archive"
VERSION="1.0.1"
RECORD="764642c9d9d466f5841e930b5abd28e79748d003fb646bfe2eac366fcaecbb2b"
MODELS="ddbb02ccf377604be3f79707a3ea3ef706a9e6c0b51d5b4db759ad6bd47fe5c4"
PACKAGES=["numpy","scipy","scikit-learn","joblib","pandas","astropy","lightgbm","extinction"]
def environment():return dict(python=platform.python_version(),packages={k:version(k) for k in PACKAGES})
def check_upstream():
    insist(sha(RES/"record.json")==RECORD and (N8/"record.sha256").read_text().strip()==RECORD,"N8 pin mismatch")
    insist(sha(BASE/"verification/sha256_manifest.txt")==MODELS and (N8/"baseline.sha256").read_text().strip()==MODELS,"N7 pin mismatch")
    from common8 import baseline_check
    baseline_check()
    rec=load(RES/"record.json")
    verify(rec["files"],RES)
    verify(rec["code"])
    verify(load(RES/"analysis_lock.json"))
    verify(load(RES/"protocol_lock.json"))
    return rec
def snapshot():
    rec=check_upstream()
    replay=N8/"replays/353a772e775743d59b267d210bcef08c"
    check=load(replay/"record.json")
    assert sha(replay/"record.json")=="bfe324b635468dcb9b5da2fa2e16f7cc78d0cdd830c5358e95efc744369d77b1"
    verify(check["files"],replay)
    assert check["code"]==rec["code"] and set(check["files"])==set(rec["files"])
    assert [k for k in rec["files"] if check["files"][k]!=rec["files"][k]]==["protocol_lock.json"]
    assert pd.read_csv(RES/"event_registry.csv").empty and load(RES/"qualification_reserve_manifest.json")["blind_opened"] is False
    paths=[*N8.glob("*.md"),*N8.glob("*.py"),*N8.glob("*.sha256"),*N8.glob("planning/*"),
           *RES.rglob("*"),replay/"record.json",BASE/"verification/sha256_manifest.txt",BASE/"model_registry.json",
           BASE/"configuration/thresholds.json",BASE/"configuration/rotations.json",BASE/"configuration/aggregation.json",
           ROOT/"v10_n7_review/results/record.json",ROOT/"v10_n7_review/reserve7.py",ROOT/"v10_n7_review/predict7.py"]
    refs=digests([p for p in paths if p.is_file()])
    rotation=load(BASE/"configuration/rotations.json")
    scores=pd.read_csv(BASE/"predictions/scores.csv",dtype={"oid":str},float_precision="round_trip").set_index("oid",verify_integrity=True)
    training=pd.read_csv(BASE/"data/training_manifest.csv",dtype={"oid":str}).set_index("oid",verify_integrity=True)
    pool=training[training.role.eq("cut")&~training.quality&training.truth.ne("Ibc")]
    assert len(pool)==295 and pool.parent.is_unique and set(pool.fold)==set(range(5))
    cuts=load(BASE/"configuration/thresholds.json")
    limits=[]
    for m in "ABCD":
        for label,(i,j) in load(BASE/"configuration/aggregation.json")["budget"].items():
            v=scores.loc[pool.index,m]
            k=len(v)*i//j
            t=sorted(v,reverse=True)[k]
            assert t==cuts[m][label]
            limits.append(dict(arm=m,budget=label,negative_n=len(v),allowed=k,threshold=t,above=sum(v>t),
                         boundary_ids="|".join(sorted(v.index[v==t])),calibration="one unseen rotation",use="replication only"))
    rot=pd.read_csv(RES/"rotation_effect.csv").query("panel=='chronological' and model=='B'").iloc[0]
    assert (rot.TP,rot.FP,rot.deltaTP,rot.deltaFP)==(1,6,0,-12)
    gate=pd.read_csv(RES/"channel_contrasts.csv").query("model=='B_gate'").set_index("panel")
    assert list(gate.loc[["development","chronological"],"TP"])==[15,1]
    assert not STATE.exists()
    csv(STATE/"legacy_thresholds.csv",limits)
    csv(STATE/"legacy_cut_parents.csv",pool[["parent","fold"]].join(scores).reset_index())
    dump(STATE/"n8_snapshot.json",dict(n8_record=RECORD,n7_manifest=MODELS,environment=environment(),sources=refs,
        replay_match_count=len(rec["files"])-1,rotations=rotation,original_cutoffs=cuts,aggregation="mean of five final per-rotation logits",
        roles=dict(A="permanent reference",B="half-strength balanced benchmark",B_gate="exploratory only",
                   C="diagnostic",D="diagnostic",i_band="separate historical study"),status="Infrastructure complete. Independent qualification pending."))
    write(STATE/"snapshot.sha256",sha(STATE/"n8_snapshot.json"))
    print("N8 snapshot",len(refs),"pinned references. All 12 original thresholds independently reproduced.")
def verify_snapshot():
    insist(sha(STATE/"n8_snapshot.json")==(STATE/"snapshot.sha256").read_text().strip(),"Snapshot changed")
    snap=load(STATE/"n8_snapshot.json")
    verify(snap["sources"])
    insist(snap["environment"]==environment(),"Execution environment differs from registered environment")
    check_upstream()
if __name__=="__main__":
    if STATE.exists():verify_snapshot()
    else:snapshot()
