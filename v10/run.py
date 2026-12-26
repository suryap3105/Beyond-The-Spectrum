"""Reproduce from verified local inputs, or restore missing files by SHA-256."""
from pathlib import Path
import os
import sys
import json
import argparse
import subprocess
import tempfile
import hashlib
import platform
import importlib.metadata
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parent
INPUTS=ROOT/"inputs"
MANIFEST=ROOT/"reproduction.json"
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify(restore=False):
    refs={}
    for name in ("inputs.json","supplement.json"):
        refs.update(json.loads((ROOT/name).read_text()))
    for name,item in refs.items():
        p=INPUTS/name
        if not p.exists() and restore:
            import requests
            url=item["url"]
            if urlparse(url).hostname=="drive.google.com":
                fid=url.split("/d/",1)[1].split("/")[0]
                url="https://drive.google.com/uc?export=download&id="+fid
            r=requests.get(url,timeout=150)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest()!=item["sha256"]:
                raise ValueError("Unavailable or changed artifact. Restore the original from "+item["url"])
            p.parent.mkdir(exist_ok=True)
            with p.open("xb") as out:
                out.write(r.content)
        if not p.is_file() or sha(p)!=item["sha256"]:
            raise ValueError("Missing or altered input "+str(p))
    print("Verified",len(refs),"research inputs",flush=True)

def snapshot():
    paths=[p for k in ("scripts","src","runs") for p in (ROOT.parent/k).rglob("*.py")]
    paths.append(ROOT.parent/"EXPERIMENTATION_HISTORY.md")
    paths+=list(ROOT.glob("*.py"))+[ROOT/k for k in ("requirements.txt","inputs.json","supplement.json",
            "confirmations.csv","ztf.yaml","README.md","REVIEW.md")]
    for folder in ("features","benchmark","results"):
        paths.extend(f for f in (ROOT/folder).glob("*") if f.is_file())
    return {p.relative_to(ROOT.parent).as_posix():sha(p) for p in sorted(paths)}

def check():
    original=json.loads(MANIFEST.read_text())
    actual=snapshot()
    bad=[k for k,v in original["sha256"].items() if actual.get(k)!=v]
    if bad:
        raise ValueError("Changed files: "+str(bad))
    print("Verified",len(actual),"source, feature, checkpoint and result files")

def run():
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["verify","restore","all","seal","report"])
    args=p.parse_args()
    verify(args.task=="restore")
    if args.task=="verify":
        check()
        return
    if args.task=="restore":
        return
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUTF8="1",
        NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/"sct-v10-numba"),PYTHONDONTWRITEBYTECODE="1")
    if args.task=="all":
        steps=["benchmark.py","cohort.py","study.py --workers 5","ablate.py","fusion.py",
               "sparse.py","route_uncertainty.py","external.py","predict.py --replay","hybrid.py --replay",
               "cadence.py","thresholds.py","audit.py","report.py"]
    else:
        steps=["report.py"] if args.task=="report" else []
    for item in steps:
        print("Running",item,flush=True)
        subprocess.run([sys.executable,"-u","-B",*item.split()],cwd=ROOT,env=env,check=True)
    if args.task in ("all","seal"):
        req=[line.split("==")[0] for line in (ROOT/"requirements.txt").read_text().splitlines() if line]
        versions={n:importlib.metadata.version(n) for n in req}
        info=dict(python=platform.python_version(),packages=versions,sha256=snapshot())
        MANIFEST.write_text(json.dumps(info,indent=2),encoding="utf-8")
        check()

if __name__=="__main__":
    run()
