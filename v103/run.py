"""Execute or verify the local V10.3 release without modifying earlier results."""
import argparse,csv,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
P=Path(__file__).resolve().parent
R=P/"results"
def sha(f):
    with f.open("rb") as handle:return hashlib.file_digest(handle,"sha256").hexdigest()
def files():
    paths=[*P.glob("*.py"),P/"design.json",*P.glob("*.md"),*R.rglob("*")]
    return {f.relative_to(P).as_posix():sha(f) for f in sorted(paths) if f.is_file()}
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["all","seal","verify","audit","report"])
    mode=ap.parse_args().action
    env=os.environ.copy()
    env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1",NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/"sct-v10-numba"))
    def execstage(cmd):
        print(cmd,flush=True)
        subprocess.run([sys.executable,"-B","-u",*cmd.split()],env=env,cwd=P,check=True)
    execstage("../v102/run.py verify")
    if mode=="all":
        if R.exists() and any(R.iterdir()):raise FileExistsError("Build in a clean copy without v103/results")
        for cmd in ["core103.py","train103.py","cal103.py","predict103.py --replay --seal","verify103.py",
                    "score103.py","uncertainty103.py","diagnose103.py","population103.py","report103.py"]:
            execstage(cmd)
    if mode=="report":execstage("report103.py")
    sealed=json.loads((R/"seal.json").read_text())["sha256"]
    for name,v in sealed.items():
        if sha(P.parent/name)!=v:raise ValueError("Changed locked source or forecast "+name)
    def rows(k):
        with (R/(k+".csv")).open(newline="",encoding="utf-8") as handle:return list(csv.DictReader(handle))
    for k,n in [("arms",384),("fits",960),("calibration_fits",2304),("paired",800),("routes",6659),("roles",25),
                ("role_draws",2400),("role_intervals",48),("screen",2),("replay",84),("population",60),("ranking_errors",64),("feasibility",8)]:
        if len(rows(k))!=n:raise ValueError("Unexpected count for "+k)
    if any(r["passed"]!=r["n"] for r in rows("replay")):raise ValueError("Raw replay mismatch")
    if mode=="audit":execstage("verify103.py")
    manifest=P/"reproduction.json"
    actual=files()
    if mode in ("all","seal"):
        if mode=="seal" and manifest.exists():raise FileExistsError("Already sealed")
        for name in ["README.md","REVIEW.md","ROADMAP.md","report103.py"]:
            if not (P/name).is_file():raise ValueError("Missing "+name)
        manifest.write_text(json.dumps({"python":sys.version,"sha256":actual},indent=2),encoding="utf-8")
    expected=json.loads(manifest.read_text())["sha256"]
    bad=[k for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k)]
    if bad:raise ValueError("Release mismatch "+str(bad))
    print("Verified V10.3",len(actual),"files including",len(sealed),"locked forecast dependencies and files")
if __name__=="__main__":run()
