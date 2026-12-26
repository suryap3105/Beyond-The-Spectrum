"""Offline release verification and fresh rebuild. All previous releases remain read-only."""
from pathlib import Path
import sys,os,json,hashlib,csv,tempfile,subprocess,argparse
P=Path(__file__).resolve().parent
R=P/"results"
def sha(p):
    with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
def files():
    paths=[P/"design.json",*P.glob("*.py"),*P.glob("*.md"),*R.rglob("*")]
    return {f.relative_to(P).as_posix():sha(f) for f in sorted(paths) if f.is_file()}
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["verify","audit","all","seal","report"])
    mode=ap.parse_args().action
    env=os.environ.copy()
    env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
          OMP_NUM_THREADS="1",NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/"sct-v10-numba"))
    def stage(cmd):
        print(cmd,flush=True)
        subprocess.run([sys.executable,"-B","-u",*cmd.split()],env=env,cwd=P,check=True)
    stage("../v103/run.py verify")
    if mode=="all":
        if R.exists() and any(R.iterdir()):raise FileExistsError("Build in a clean project copy without v104/results")
        for cmd in ["train104.py","policy104.py","predict104.py --replay","variation104.py",
                "verify104.py --seal","score104.py","risk104.py","diagnose104.py","report104.py"]:stage(cmd)
    if mode=="audit":stage("verify104.py")
    if mode=="report":stage("report104.py")
    locked=json.loads((R/"seal.json").read_text())["sha256"]
    for k,v in locked.items():
        if sha(P.parent/k)!=v:raise ValueError("Changed forecast input "+k)
    def rows(name):
        with (R/(name+".csv")).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
    for k,n in [("fits",768),("controls",32),("calibration",1056),("replay",352),("paired",1080),
                ("screen",2),("stress",80),("variation",108),("agreement",144),("draws",12312),
                ("selective",1152),("variation_paired",360),("feasibility",24),("stage_swaps",240),("roles_lgb",1800),("roles_extra",1800)]:
        actual=len(rows(k))
        if actual!=n:raise ValueError(f"Incomplete {k} ({actual}, expected {n})")
    if any(r["passed"]!=r["n"] for r in rows("replay")):raise ValueError("Incomplete replay")
    if len(list((R/"models").glob("*.joblib")))!=48:raise ValueError("Missing fitted classifiers")
    manifest=P/"reproduction.json"
    actual=files()
    if mode in ("seal","all"):
        if mode=="seal" and manifest.exists():raise FileExistsError("This release already has a manifest")
        for k in ["README.md","REVIEW.md","ROADMAP.md","report104.py"]:
            if not (P/k).is_file():raise ValueError("Required release file "+k)
        manifest.write_text(json.dumps(dict(python=sys.version,sha256=actual),indent=2),encoding="utf-8")
    expected=json.loads(manifest.read_text())["sha256"]
    bad=[k for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k)]
    if bad:raise ValueError("Release mismatch "+str(bad))
    print("Verified V10.4",len(actual),"files and",len(locked),"sealed dependencies and prediction artifacts")
if __name__=="__main__":run()
