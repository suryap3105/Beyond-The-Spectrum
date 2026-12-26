"""Offline V10.5 reconstruction. Work only in a fresh copy for a full build."""
import argparse,csv,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
P=Path(__file__).resolve().parent
R=P/"results"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def inventory():
    src=[P/"design.json",*P.glob("*.py"),*P.glob("*.md"),*R.rglob("*")]
    return {f.relative_to(P).as_posix():sha(f) for f in sorted(src) if f.is_file()}
def run():
    a=argparse.ArgumentParser()
    a.add_argument("action",choices=["all","seal","audit","verify","report"])
    mode=a.parse_args().action
    env=os.environ.copy()
    env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
         OMP_NUM_THREADS="1",NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/"sct-v10-numba"))
    def stage(cmd):
        print(cmd,flush=True)
        subprocess.run([sys.executable,"-B","-u",*cmd.split()],env=env,cwd=P,check=True)
    stage("../v104/run.py verify")
    if mode=="all":
        if R.exists() and any(R.iterdir()):raise FileExistsError("Use a separate copy without v105/results")
        for name in ["base105.py","train105.py","validate105.py","select105.py","confirm105.py","nested105.py",
                     "retention105.py","effects105.py","envelope105.py","predict105.py --replay --seal","audit105.py",
                     "ledger105.py","frontier105.py","variance105.py","components105.py","noise105.py","verify105.py","readiness105.py --save","report105.py"]:
            stage(name)
    if mode=="audit":
        stage("verify105.py")
        stage("validate105.py")
        stage("readiness105.py")
    if mode=="report":stage("report105.py")
    for m in ["plan","seal"]:
        files=json.loads((R/(m+".json")).read_text())["sha256"]
        for k,v in files.items():
            if sha(P.parent/k)!=v:raise ValueError("Changed locked file "+k)
    def rows(k):
        with (R/(k+".csv")).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
    for name,n in [("masks",131),("policies",1728),("roles",4596),("development/full_grid",13824),
             ("development/selection",30),("development/confirmation_fits",108),("development/nested_metrics",16),
             ("feature_inference",56),("seed_checks",28),("training_ledger",2898),("coverage_ledger",131),
             ("anchors",2096),("gate_envelope",16),("budget_envelope",15),("retention",36),("stage_intervals",48),("cell_counts",131),("frontier",576),("threshold_support",4320),("stage_misses",2880),("comparable_margins",144),("variance_shares",3937),("variation_contrasts",341)]:
        actual=len(rows(name))
        if actual!=n:raise ValueError(f"{name} expected {n}, found {actual}")
    assert len(list((R/"banks").glob("*.npz")))==161 and len(list((R/"factorial").glob("*.npz")))==161
    assert sum(int(r["scored"]) for r in rows("coverage_ledger"))==226368
    assert all(r["passed"]==r["n"] for r in rows("development/replay"))
    assert len(rows("later"))>0 and len(rows("common_support"))>0
    manifest=P/"reproduction.json"
    actual=inventory()
    if mode in ("all","seal"):
        if mode=="seal" and manifest.exists():raise FileExistsError("Release already sealed")
        for k in ["README.md","ROADMAP.md","REVIEW.md","report105.py","verify105.py","results/readiness.json"]:
            if not (P/k).is_file():raise FileNotFoundError(k)
        manifest.write_text(json.dumps(dict(python=sys.version,sha256=actual),indent=2),encoding="utf-8")
    expected=json.loads(manifest.read_text())["sha256"]
    bad=[n for n in set(expected)|set(actual) if expected.get(n)!=actual.get(n)]
    if bad:raise ValueError("Release mismatch "+str(bad))
    print("Verified V10.5",len(actual),"files,",len(files),"sealed inputs and forecasts")
if __name__=="__main__":run()
