"""Local, offline V10.2 build. Verification never re-locks changed files."""
import os,hashlib,json,sys,subprocess,tempfile
from pathlib import Path
P=Path(__file__).resolve().parent
R=P/"results"
def sha(f):
    with f.open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
def digest():
    paths=[*P.glob("*.py"),*P.glob("*.md"),P/"design.json",*R.rglob("*")]
    return {p.relative_to(P).as_posix():sha(p) for p in sorted(paths) if p.is_file()}
def main():
    import argparse
    arg=argparse.ArgumentParser()
    arg.add_argument("action",choices=["verify","all","report","seal"])
    a=arg.parse_args().action
    env=os.environ.copy()
    env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
         OMP_NUM_THREADS="1",NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/"sct-v10-numba"))
    def execute(cmd):
        subprocess.run([sys.executable,"-B","-u",*cmd.split()],env=env,cwd=P,check=True)
    execute("../v101/run.py verify")
    if a=="all":
        if R.exists() and any(R.iterdir()):raise FileExistsError("Build in a fresh copy without v102/results")
        for cmd in ["physical.py","study102.py","predict102.py --check","refits102.py --seal","score102.py",
                    "check102.py","diagnose102.py","report102.py"]:execute(cmd)
    if a=="report":execute("report102.py")
    seal=json.loads((R/"seal.json").read_text())["sha256"]
    for k,v in seal.items():
        if sha(P.parent/k)!=v:raise ValueError("Changed sealed input "+k)
    import csv
    def read(name):
        with (R/(name+".csv")).open(newline="") as f:return list(csv.DictReader(f))
    for name,n in [("arms",38),("paired",432),("screen",11),("refits",1200),("refit_summary",36),
                   ("checkpoint_checks",4),("replay",4),("sensitivity",60),("split",4596),("gates",144)]:
        if len(read(name))!=n:raise ValueError("Incomplete table "+name)
    if {v["stamp"] for v in read("refits")}!={sha(R/"seal.json")}:raise ValueError("Mismatched refits")
    if any(r["n"]!=r["passed"] or r["n"]!=r["decisions"] for r in read("replay")):raise ValueError("Raw replay failed")
    f=P/"reproduction.json"
    actual=digest()
    if a in ("all","seal"):
        if not all((P/k).is_file() for k in ["README.md","REVIEW.md","ROADMAP.md"]):raise ValueError("Missing documentation")
        if a=="seal" and f.exists():raise FileExistsError("Existing release is sealed")
        f.write_text(json.dumps(dict(python=sys.version,sha256=actual),indent=2),encoding="utf-8")
    expected=json.loads(f.read_text())["sha256"]
    bad=[k for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k)]
    if bad:raise ValueError("Changed release files "+str(bad))
    print("V10.2 verified",len(actual),"artifacts and",len(seal),"sealed dependencies, code and prediction files")
if __name__=="__main__":main()
