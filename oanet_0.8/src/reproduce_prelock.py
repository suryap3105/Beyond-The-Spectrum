"""Offline replay of phases 0–3. Does not open, create or score a final test."""
from common import *
import hashlib, shutil, tempfile

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def replay():
    if (ROOT/"data/processed/FINAL_TEST_IDS.txt").exists():raise RuntimeError("Sealed")
    assert git("status","--porcelain","--","src","tests","configs","preregistration","requirements.txt")==""
    (ROOT/"runs/tmp").mkdir(parents=True,exist_ok=True)
    dst=Path(tempfile.mkdtemp(prefix="fresh-",dir=ROOT/"runs/tmp"))
    print(dst,flush=True)
    cache=str(ROOT/".uv-cache")
    env=dst/".venv"
    py=env/"Scripts/python.exe"
    def command(*args):
        subprocess.run(list(map(str,args)),check=True,cwd=dst)
    command("uv","venv","--offline","--cache-dir",cache,"--python",sys.executable,env)
    command("uv","pip","install","--offline","--cache-dir",cache,"--python",py,"-r",ROOT/"requirements.txt")
    for d in ("configs","preregistration","src","tests","data/raw/fink","data/raw/literature"):
        shutil.copytree(ROOT/d,dst/d)
    for k in ("BTS.csv","BTS.json"):shutil.copyfile(ROOT/"data/raw"/k,dst/"data/raw"/k)
    for name in ("data/processed","figures","results","runs/tmp"):
        (dst/name).mkdir(parents=True)
    print("Starting new process with empty output directories",flush=True)
    try:
        for script in ("src/phase0_all.py","src/phase1.py","src/phase2_all.py","src/phase3_all.py","src/papers.py","src/literature.py","tests/test_protocol.py"):
            print(script,flush=True)
            with open(dst/(Path(script).stem+".log"),"w",encoding="utf8") as f:
                completed=subprocess.run([str(py),"-B","-X","utf8",script],stdout=f,stderr=f,cwd=dst)
            if completed.returncode:
                print((dst/(Path(script).stem+".log")).read_text(encoding="utf8")[-1400:])
                completed.check_returncode()
    finally:
        if (dst/"runs/RUNLOG.csv").exists():
            with open(ROOT/"runs/RUNLOG.csv","a",encoding="utf8",newline="") as log:
                log.write((dst/"runs/RUNLOG.csv").read_text(encoding="utf8"))
    targets=["ERRATA_0.7.4.md","data/DATA_CARD.md","configs/legacy_environment.txt"]
    for d in ("results","figures","data/processed"):
        targets.extend(p.relative_to(dst).as_posix() for p in (dst/d).glob("*") if p.name!="unit_tests.txt")
    missing=set(json.loads((ROOT/"configs/replay_outputs.json").read_text()))-set(targets)
    if missing:raise AssertionError(sorted(missing))
    table=[(name,sha(ROOT/name),sha(dst/name)) for name in sorted(targets)]
    with open(OUT/"reproduction.csv","w",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["artifact","original_sha256","replay_sha256","identical"])
        for name,a,b in table:writer.writerow([name,a,b,a==b])
    different=[name for name,a,b in table if a!=b]
    stats=dict(scope="pre-lock 0–3 and context tables",commit=git("rev-parse","HEAD"),compared=len(table),different=different,
               runtime=sys.version.split()[0],legacy="read-only archived interpreter and historical model inputs reused")
    write(OUT/"reproduction.json",json.dumps(stats,indent=2))
    print(stats)
    if different:raise AssertionError(different)
if __name__=="__main__":
    with run("pre-lock","fresh","requirements.txt"):
        replay()
