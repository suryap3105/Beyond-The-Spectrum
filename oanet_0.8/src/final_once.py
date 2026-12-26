"""Single-use G7 entry. No sealed path is opened before explicit, committed authorization."""
from approved import *
from learning import predict,transform
from photometry import vectors,compute
from frozen_check import verify
import pandas as pd,numpy as np,lightgbm as lgb
from scipy.special import expit
import io

def sha(blob):return hashlib.sha256(blob).hexdigest()

def configured():
    # The original configuration received an explicit NO-GO. A new authorization
    # must name the separate amended candidate. Loading this config reads no survey rows.
    from recall_policy import guard, PROPOSED, AMENDMENT, AMEND_SHA
    base=guard()
    registered(PROPOSED)
    registered("preregistration/recall_candidate.sha256")
    c=ROOT/PROPOSED
    expected=Path("preregistration/recall_candidate.sha256").read_text().split()[0]
    if sha(c.read_bytes())!=expected:raise ValueError("Configuration mismatch")
    config=json.loads(c.read_text())
    if config["files"].get(AMENDMENT)!=AMEND_SHA:raise ValueError("Missing development amendment")
    for label in ("baseline","final"):
        if dict(config[label],cutoff=base[label]["cutoff"])!=base[label]:
            raise ValueError("Amendment changed the model")
    for file,digest in config["files"].items():
        if sha(Path(file).read_bytes())!=digest:raise ValueError("Mismatch "+file)
    if sha((ARCH/"verification/sha256_manifest.txt").read_bytes())!=config["frozen_manifest"]:raise ValueError("Archive changed")
    verify()
    models={}
    for tag in ("baseline","final"):
        spec=config[tag]
        for filename,digest in spec["artifacts"].items():
            if sha(Path(filename).read_bytes())!=digest:raise ValueError(filename)
            if filename not in models:models[filename]=lgb.Booster(model_file=filename)
    return expected,config,models

def forecast(frame,spec,models):
    rank=predict([models[k] for k in spec["artifacts"]],frame,spec["options"])
    p=transform(rank,spec["calibration"])
    call=np.zeros(len(p),bool) if spec["abstain_all"] else p>=spec["cutoff"]
    return rank,p,call

def native(q):
    # Only the minimal photometric fields go to the legacy reader via a pipe.
    obs=q.loc[q.ebv.between(0,1),["oid","pid","mjd","band","flux","sigma","ebv","trigger"]]
    env={k:v for k,v in os.environ.items() if not k.startswith(("PYTHON","__PY","_PYTHON"))}
    r=subprocess.run([str(P/".venv-v10/Scripts/python.exe"),"-E","-B","-X","utf8","src/legacy_pipe.py"],
        input=obs.to_csv(index=False,float_format="%.17g").encode(),stdout=subprocess.PIPE,env=env,check=True)
    h=pd.read_csv(io.BytesIO(r.stdout),float_precision="round_trip").set_index("oid",verify_integrity=True)
    assert set(h.index)==set(obs.oid)
    return h

def summarize_inputs(rows):
    a=rows.drop_duplicates("parent").set_index("parent")[["oid","type","family","source","registry_screen","strict_exact","n","trigger","peak_year"]]
    a["y"]=a.family.eq("Ibc").astype(int)
    a["peak_mag"]=rows.groupby("parent").magpsf.min()
    a["span"]=rows.groupby("parent").mjd.max()-a.trigger
    a["redshift"]=np.nan
    return a.sort_index()

def evaluate_memory(rows,config,models,reader=native):
    meta=summarize_inputs(rows)
    inputs=compute(vectors(rows).items()).loc[meta.index]
    cache={}
    for tag in ("baseline","final"):
        spec=config[tag]
        if spec["model"] in cache:
            rank=cache[spec["model"]]
            p=transform(rank,spec["calibration"])
            calls=np.zeros(len(p),bool) if spec["abstain_all"] else p>=spec["cutoff"]
        else:
            rank,p,calls=forecast(inputs,spec,models)
            cache[spec["model"]]=rank
        meta[tag]=rank
        meta[tag+"_prob"]=p
        meta[tag+"_call"]=calls
    h=reader(rows)
    meta["supported"]=meta.oid.map(h.supported).eq(True)
    cuts=json.loads((ARCH/"configuration/thresholds.json").read_text())
    for label,arm in zip("AB","HB"):
        raw=meta.oid.map(h[arm])
        meta[arm+"_native"]=raw
        meta[arm]=meta[arm+"_prob"]=expit(raw)
        meta[arm+"_call"]=raw.gt(cuts[label]["binding"])&meta.supported
    return meta

def execute():
    approved()
    approval="preregistration/G7_GO.md"
    if not Path(approval).is_file():raise PermissionError("No author G7 GO")
    registered(approval)
    replay=json.loads((OUT/"dev_reproduction.json").read_text())
    if replay["different"] or not replay["outputs"]:raise PermissionError("Incomplete clean replay")
    expected,config,models=configured()
    if Path(approval).read_text(encoding="utf8").splitlines()[0]!="G7 GO "+expected:
        raise PermissionError("G7 approval does not name this exact model")
    receipt=json.loads(Path("preregistration/FINAL_LOCK.json").read_text())
    data=ROOT/"data/processed"
    dest=ROOT/"runs/G7"
    if (OUT/"final_predictions.csv").exists() or dest.exists():raise FileExistsError("G7 already attempted")
    dest.mkdir(exist_ok=False)
    write(dest/"OPENED.txt",now()+" "+expected)
    # Read each sealed artifact exactly once. All subsequent work uses cached in-memory bytes.
    ids=(data/"FINAL_TEST_IDS.txt").read_bytes()
    blob=(data/"sealed.parquet").read_bytes()
    if sha(ids)!=receipt["ids_sha256"] or sha(blob)!=receipt["sealed_sha256"]:
        raise ValueError("Seal mismatch. Do not repeat.")
    rows=pd.read_parquet(io.BytesIO(blob))
    if not rows.tns_match.eq(True).all() or not rows.unmatched_exact.eq(True).all():
        raise ValueError("Unexpected stored agreement flags")
    if sorted(rows.oid.unique())!=ids.decode().splitlines():raise ValueError("Identity mismatch")
    if rows.parent.nunique()!=receipt["parent_count"]:raise ValueError("Parent count mismatch")
    scores=evaluate_memory(rows,config,models)
    scores.to_csv(OUT/"final_predictions.csv",float_format="%.17g",lineterminator="\n")
    error=scores.index[scores.final_call.ne(scores.y.astype(bool))]
    rows.loc[rows.parent.isin(error),["parent","mjd","band","flux","sigma"]].to_parquet(dest/"error_visits.parquet",index=False)
    write(dest/"COMPLETE.txt",now()+" "+sha((OUT/"final_predictions.csv").read_bytes()))

if __name__=="__main__":
    if sys.argv[1:]!=["--once-after-G7-GO"]:raise PermissionError("Explicit G7 authorization required")
    with run(7,"7.1","configs/recall_candidate.json"):execute()
