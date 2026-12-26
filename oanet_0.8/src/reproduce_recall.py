"""Replay the recall amendment offline. Explicit development-only inputs, no survey collection or holdout."""
from common import Path, ROOT, OUT, run, write, sys, subprocess, csv, json
from recall_policy import AMENDMENT, digest
import tempfile, shutil

def replay():
    inputs=["requirements.txt","data/processed/development.parquet","data/processed/dev_features.parquet",
            "results/dev_reproduction.csv","results/dev_reproduction.json","results/calibration_predictions.csv",
            "results/oof_villar.csv"]
    cache=ROOT/".uv-cache"
    (ROOT/"runs/tmp").mkdir(exist_ok=True,parents=True)
    dst=Path(tempfile.mkdtemp(prefix="recall-",dir=ROOT/"runs/tmp"))
    py=dst/".venv/Scripts/python.exe"
    subprocess.run(["uv","venv","--offline","--cache-dir",cache,"--python",sys.executable,dst/".venv"],check=True)
    subprocess.run(["uv","pip","install","--offline","--cache-dir",cache,"--python",py,"-r","requirements.txt"],check=True)
    for folder in ("src","configs","preregistration"):
        shutil.copytree(ROOT/folder,dst/folder,ignore=shutil.ignore_patterns("__pycache__","recall_candidate.json","recall_candidate.sha256","G7_GO.md"))
    if not (dst/"src/recall_candidate.py").is_file() or (dst/"configs/recall_candidate.json").exists():
        raise RuntimeError("Expected the decision script without its output")
    for folder in ("data/processed","runs","results","figures"):(dst/folder).mkdir(parents=True,exist_ok=True)
    for item in inputs:shutil.copyfile(ROOT/item,dst/item)
    try:
        for name in ("recall_policy","registry_audit","recall_support","recall_candidate","recall_figure"):
            print("Running",name,flush=True)
            log=dst/(name+".log")
            with log.open("w",encoding="utf8") as h:
                r=subprocess.run([py,"-B","-X","utf8","src/"+name+".py"],cwd=dst,stdout=h,stderr=h)
            if r.returncode:print(log.read_text(encoding="utf8")[-1600:])
            r.check_returncode()
    finally:
        if (dst/"runs/RUNLOG.csv").is_file():
            with open(ROOT/"runs/RUNLOG.csv","a",encoding="utf8",newline="") as h:
                h.write((dst/"runs/RUNLOG.csv").read_text(encoding="utf8"))
    files=["configs/recall_candidate.json","preregistration/recall_candidate.sha256"]
    for folder in ("results","figures"):
        files.extend(f.relative_to(dst).as_posix() for f in (dst/folder).iterdir() if f.relative_to(dst).as_posix() not in inputs)
    rows=[]
    for f in sorted(files):
        a=digest(ROOT/f);b=digest(dst/f)
        rows.append([f,a,b,a==b])
    with (OUT/"amendment_reproduction.csv").open("w",encoding="utf8",newline="") as h:
        w=csv.writer(h,lineterminator="\n")
        w.writerow(["artifact","original","replay","equal"]);w.writerows(rows)
    stat=dict(outputs=len(rows),different=[f for f,a,b,ok in rows if not ok],inputs=inputs)
    write(OUT/"amendment_reproduction.json",json.dumps(stat,indent=2))
    print(stat)
    if stat["different"]:raise ValueError("Amendment replay differs")

if __name__=="__main__":
    with run("verification","clean-recall",AMENDMENT):replay()
