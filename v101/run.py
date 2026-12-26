"""V10.1 local runner. Inputs and the frozen earlier release are read-only by design."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,tempfile
HERE=Path(__file__).resolve().parent
V=HERE.parent/"v10"
S=HERE/"sources"
R=HERE/"results"
def sha(f):
    with f.open("rb") as g:return hashlib.file_digest(g,"sha256").hexdigest()
def digests(files):
    return {f.relative_to(HERE.parent).as_posix():sha(f) for f in sorted(set(files)) if f.is_file()}

def source_files():
    return [*S.rglob("*"),HERE/"reports.csv",HERE/"lookups.csv",V/"reproduction.json",HERE/"design.json"]

def derived():
    return [*HERE.glob("*.py"),*HERE.glob("*.md"),HERE/"sources.json",*R.glob("*"),*R.joinpath("models").glob("*.joblib")]

def check(paths,manifest):
    h=digests(paths)
    expected=json.loads(manifest.read_text())["sha256"]
    bad=[n for n,d in expected.items() if h.get(n)!=d]
    if bad:raise ValueError("Hash mismatch "+str(bad))
    print("Verified",len(expected),"files in",manifest.name,flush=True)

def lock(items,name):
    (HERE/name).write_text(json.dumps(dict(python=sys.version,sha256=digests(items)),indent=2),encoding="utf-8")

def run():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["verify","lock-inputs","seal","report","all"])
    args=p.parse_args()
    if args.action=="lock-inputs":
        if (HERE/"sources.json").exists():raise FileExistsError("Source manifest is already sealed")
        lock(source_files(),"sources.json")
    check(source_files(),HERE/"sources.json")
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUTF8="1",
               NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/"sct-v10-numba"),PYTHONDONTWRITEBYTECODE="1")
    def execute(cmd):
        print("Running",cmd,flush=True)
        subprocess.run([sys.executable,"-B","-u",*cmd.split()],check=True,env=env,cwd=HERE)
    if args.action=="lock-inputs":return
    execute("../v10/run.py verify")
    if args.action=="all":
        for cmd in ["build.py","study101.py","score.py","channels.py","sensitivity.py","predict101.py --replay",
                    "verify101.py","refit.py --workers 6","review.py"]:
            execute(cmd)
    if args.action=="report":execute("review.py")
    if args.action in ("seal","all"):
        lock(derived(),"reproduction.json")
    check(derived(),HERE/"reproduction.json")

if __name__=="__main__":run()
