"""R3 execution common code. No model or score loader at import time."""
from pathlib import Path
import os,sys,json,hashlib,time,tempfile
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"R2"))
import experiment as exp
from experiment import np,pd,git,read,save,write,utc,sha,require,ci,rate,md,weights,wilson,before
import logging
CFG="configs/R3_robustness.json"
PIN="94b33670b559d5ed6df91464b3942b43011b85eef4099acdd442e7d309443421"
REG="438e148cff958a0cda693ea85e2b5556230468cb"
require(sha(CFG)==PIN,"R3 design")
D=json.loads(Path(CFG).read_text())
SEED=D["seed"];REP=D["draws"];K=D["K"];YEARS=D["years"]
OUT=ROOT/"R3/evidence"
LADDER=ROOT/"R2/evidence/ladder"
DEV="data/processed/development.parquet"
FEATURES=[f"{b}_{k}" for b in D["bands"] for k in D["features"]]
def verify(task):
    for name in (CFG,D["plan"]):
        require(git("hash-object",name)==git("rev-parse",REG+":"+name),name)
    require(not git("diff","--name-only","--no-renames","--diff-filter=MDTUXB",D["base"]),"Earlier files changed")
    require(not git("status","--porcelain","--","R3/*.py"),"Commit Step 3 scripts before execution")
    require(sha(exp.CFG)==D["step2_sha256"] and exp.K==K==10 and exp.SEED==SEED and exp.REP==REP,"R2 mismatch")
    exp.check_input(DEV)
    if task!="leakage":
        p=OUT/"leakage"
        info=json.loads((p/"result.json").read_text())
        require(info["status"]=="pass" and info["input"]==sha(DEV) and info["plan"]==PIN and
          info["script"]==sha("R3/leakage.py") and json.loads((p/"run.json").read_text())["status"]=="ok","STOP. Audit has not cleared")
@contextmanager
def run(task):
    verify(task)
    tmp=ROOT/"runs/tmp"
    tmp.mkdir(exist_ok=True,parents=True)
    path=(OUT if "--record" in sys.argv else Path(tempfile.mkdtemp(prefix="r3-",dir=tmp)))/task
    path.mkdir(parents=True,exist_ok=False)
    receipt=dict(task=task,utc=utc(),commit=git("rev-parse","HEAD"),sha256=PIN,config=CFG,seed=SEED)
    print(path,flush=True); start=time.monotonic()
    try:
        yield path
        receipt["status"]="ok"
    except BaseException as e:
        receipt["status"]=repr(e)[:450]
        raise
    finally:
        receipt["runtime_seconds"]=round(time.monotonic()-start,3)
        write(path/"run.json",json.dumps(receipt,indent=2))
def summary(arr,dec=4):
    valid=arr[1:][np.isfinite(arr[1:])]
    ok=len(valid)>=D["min_valid"] and np.isfinite(arr[0])
    lo,hi=np.quantile(valid,[.025,.975]) if ok else (np.nan,np.nan)
    return dict(value=arr[0],low=lo,high=hi,valid=len(valid),summary=ci(arr[0],lo,hi,dec),
        direction="unsupported" if not ok else "higher" if lo>0 else "lower" if hi<0 else "inconclusive")
def tab(cols,rows):return md(pd.DataFrame(rows,columns=cols.split("|")))
def inputs():
    verify("diagnostics")
    t,dev,m=exp.development()
    z=t[t.fold.ge(2019)].copy()
    for source,key in [("original","ref"),("A","A"),("B","raw")]:
        a=read(LADDER,"predictions_"+source).set_index("parent").sort_index()
        require(a.index.equals(z.index) and np.array_equal(a.fold.to_numpy(int),z.fold.to_numpy(int)) and a.y.equals(z.y) and a.covered.all(),"Prediction alignment")
        z[key]=a.raw
        if source=="B":z["platt"]=a.platt
    meta=pd.read_parquet(DEV,columns=["parent","spectrum_link","label_source","classification_utc"]).groupby("parent").first()
    z=z.join(meta)
    basic=read(LADDER,"basic").set_index("parent")
    z["epochs"]=basic.g_epochs+basic.r_epochs
    return z,z.loc[dev.index].copy(),z.loc[m.index].copy()
def flag(g,key="raw"):
    return g.groupby("fold")[key].rank(method="max",ascending=False).le(K)
