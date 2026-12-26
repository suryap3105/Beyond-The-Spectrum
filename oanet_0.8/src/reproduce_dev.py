"""Repeat phases 4–6 in an empty tree using development.parquet as the only survey input.
No read or stat of either sealed artifact, the parent list, prior all-year rows, or post-test predictions.
"""
from approved import *
import shutil,tempfile

def replay():
    approved()
    (ROOT/"runs/tmp").mkdir(exist_ok=True,parents=True)
    dst=Path(tempfile.mkdtemp(prefix="devcheck-",dir=ROOT/"runs/tmp"))
    print(dst,flush=True)
    cache=ROOT/".uv-cache"
    py=dst/".venv/Scripts/python.exe"
    subprocess.run(["uv","venv","--offline","--cache-dir",cache,"--python",sys.executable,dst/".venv"],check=True)
    subprocess.run(["uv","pip","install","--offline","--cache-dir",cache,"--python",py,"-r","requirements.txt"],check=True)
    for d in ["src","tests","configs","preregistration"]:
        shutil.copytree(ROOT/d,dst/d,ignore=shutil.ignore_patterns("final_model.sha256","final_model.json","__pycache__"))
    for d in ["results","runs/tmp","data/processed","figures"]:(dst/d).mkdir(parents=True,exist_ok=True)
    for f in ("requirements.txt","data/processed/development.parquet","results/literature_sources.json"):
        shutil.copyfile(ROOT/f,dst/f)
    try:
        for phase in ["phase4","phase5_all","phase6_all"]:
            print(phase,flush=True)
            with open(dst/(phase+".log"),"w",encoding="utf8") as log:
                r=subprocess.run([py,"-B","-X","utf8","src/"+phase+".py"],cwd=dst,stdout=log,stderr=log)
            if r.returncode:print((dst/(phase+".log")).read_text(encoding="utf8")[-1500:])
            r.check_returncode()
    finally:
        if (dst/"runs/RUNLOG.csv").exists():
            with open(ROOT/"runs/RUNLOG.csv","a",encoding="utf8",newline="") as log:
                log.write((dst/"runs/RUNLOG.csv").read_text(encoding="utf8"))
    names=["configs/final_model.json","preregistration/final_model.sha256"]
    for directory in ("results","figures","models","data/processed"):
        names.extend(f.relative_to(dst).as_posix() for f in (dst/directory).glob("*")
                if f.name not in ("unit_tests.txt","literature_sources.json","development.parquet"))
    def checksum(f):
        with f.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
    results=[]
    for f in sorted(names):
        # Only files freshly produced by these commands are compared.
        results.append((f,checksum(ROOT/f),checksum(dst/f)))
    with (OUT/"dev_reproduction.csv").open("w",encoding="utf8",newline="") as h:
        writer=csv.writer(h,lineterminator="\n")
        writer.writerow(["file","original","replay","equal"])
        for f,a,b in results:writer.writerow([f,a,b,a==b])
    differences=[f for f,a,b in results if a!=b]
    stat=dict(outputs=len(results),different=differences,scope="4–6, fresh environment from development partition only")
    write(OUT/"dev_reproduction.json",json.dumps(stat,indent=2))
    print(stat)
    if differences:raise ValueError("Reproduction differs")
if __name__=="__main__":
    with run("verification","clean-development",PLAN):
        replay()
