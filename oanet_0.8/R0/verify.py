"""Check deterministic evidence against a clean R0 replay and protect all baseline files."""
from core import *

def verify(temp,record):
    base=ROOT/"R0/evidence"
    tmp=(ROOT/temp).resolve()
    require(tmp.parent==(ROOT/"runs/tmp").resolve() and tmp.name.startswith("r0-"),"R0 replay directory required")
    def files(folder):
        return {p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!="RUNLOG.jsonl"}
    def stages(folder):
        items=[json.loads(s) for s in (folder/"RUNLOG.jsonl").read_text().splitlines()]
        require(all(r["status"]=="ok" and r["sha256"]==HASH for r in items),"Audit log error")
        return [r["task"] for r in items]
    expected=files(base)
    actual=files(tmp)
    require(stages(tmp)==stages(base) and "R0-tests" in stages(tmp),"Incomplete run")
    require(expected==actual and "checks.csv" in expected,"R0 evidence mismatch")
    require(not git("diff","--name-only","--no-renames","--diff-filter=MDTUXB",B),"Baseline file changed")
    require(not (ROOT/"runs/G7").exists() and not (ROOT/"results/final_predictions.csv").exists(),"Unexpected final run")
    require(read(base,"checks").status.eq("pass").all(),"Failed numerical checks")
    if record:
        dest=ROOT/"R0/verification"
        dest.mkdir(exist_ok=False)
        save(dest,"replay_match",[dict(file=k,record=expected[k],replay=actual[k],equal=True) for k in sorted(expected)])
        write(dest/"replay.jsonl",(tmp/"RUNLOG.jsonl").read_text(encoding="utf8"))
        write(dest/"receipt.json",json.dumps(dict(author="Surya",utc=utc(),config_sha256=HASH,
            baseline=B,unchanged_baseline=True,non_log_files=len(expected),checks=len(read(base,"checks")),
            no_G7_run=True,scope="development-only replay, same pinned environment"),indent=2))
    print(len(expected),"non-log files matched. Baseline unchanged. No G7 run.")
if __name__=="__main__":verify(sys.argv[1],"--save" in sys.argv[2:])
