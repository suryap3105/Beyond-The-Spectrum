"""N8 shared paths, protection against overwrites, and digest checks."""
import os,sys,hashlib,json,shutil
from pathlib import Path
if not __debug__:raise RuntimeError("Run with assertions enabled")
for key in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:os.environ[key]="1"
sys.dont_write_bytecode=True
W=Path(__file__).resolve().parent
R=W.parent
N=R/"v10_n7_review"
BASE=R/"v10_n7_baseline"
OUT=Path(os.environ.get("N8_OUTPUT",W/"results")).resolve()
assert OUT==W/"results" or OUT.parent==W/"replays"
sys.path.insert(0,str(N))
if "N7_OUTPUT" in os.environ:raise RuntimeError("Unset N7_OUTPUT to target the sealed official run")
from common7 import B,V,T,Q,CAP,features,populations,read,sha,num,threshold,ranked,ppv,np,pd
S=N/"results"
F=R/"v104c/results"
A=R/"v10_n6/results"
Y=R/"v10_npp/results"
MODELS=dict(A="frozen_H",B="balanced_B",C="learned_recovery_C",D="confuser_suppression_D")
BRANCHES=["Ib","Ic","Ic_BL","Ibn","Ibc_unspecified"]
def insist(ok,msg):
    if not ok:raise ValueError(msg)
def load(p):return json.loads(p.read_text(encoding="utf-8"))
def write(p,content):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8",newline="\n") as f:f.write(content.strip()+"\n")
def dump(p,obj):write(p,json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False))
def csv(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(d,pd.DataFrame):d=pd.DataFrame(d)
    assert d.columns.is_unique
    d.to_csv(p,mode="x",index=False,float_format="%.17g",lineterminator="\n",
             compression={"method":"gzip","mtime":0} if p.suffix==".gz" else None)
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    with src.open("rb") as a,dst.open("xb") as b:shutil.copyfileobj(a,b)
    assert sha(src)==sha(dst)
def digests(paths,base=R):return {p.relative_to(base).as_posix():sha(p) for p in sorted(set(paths))}
def verify(items,base=R):
    for key,digest in items.items():
        p=base/key
        insist(p.resolve().is_relative_to(base) and p.is_file() and sha(p)==digest,"Digest mismatch "+str(key))
def baseline_check(full=False):
    lock=BASE/"verification/sha256_manifest.txt"
    assert sha(lock)==(W/"baseline.sha256").read_text().strip()
    refs={k:h for h,k in (a.split("  ",1) for a in lock.read_text().splitlines())}
    verify(refs,BASE)
    if full:verify(load(BASE/"verification/source_hashes.json"))
    else:verify(load(S/"record.json")["files"])
def panels():
    _,_,p=populations()
    return {k:p[k] for k in ["development","chronological","enriched","later_known"]}
def cuts():return load(BASE/"configuration/thresholds.json")
def scores(single=False):
    return read(BASE/"predictions"/("single_rotation.csv" if single else "scores.csv"))
def mdtable(d):
    def cell(v):
        if pd.isna(v):return "—"
        if isinstance(v,(float,np.floating)):return f"{v:.3f}"
        return str(v).replace("|","/")
    return "\n".join("| "+" | ".join(cell(x) for x in row)+" |" for row in [d.columns,["---"]*len(d.columns),*d.itertuples(index=False,name=None)])
