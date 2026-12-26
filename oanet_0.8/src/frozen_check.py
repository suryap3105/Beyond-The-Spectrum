"""Read only the frozen model files, configuration and pin. No data or predictions."""
from common import *
import hashlib

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def verify():
    manifest=ARCH/"verification/sha256_manifest.txt"
    if sha(manifest)!=(P/"v10_n8/baseline.sha256").read_text().strip():
        raise ValueError("External baseline pin mismatch")
    rows=[]
    for line in manifest.read_text().splitlines():
        expected,path=line.split("  ",1)
        if not (path.startswith(("models/frozen_H/","models/balanced_B/","configuration/")) or path=="model_registry.json"):
            continue
        f=(ARCH/path).resolve()
        if not f.is_relative_to(ARCH.resolve()):raise ValueError("Unexpected path")
        rows.append((path,expected,sha(f)))
    if not all(any(tag in p for p,_,_ in rows) for tag in ("frozen_H/","balanced_B/","configuration/")):
        raise ValueError("Incomplete manifest")
    with (OUT/"frozen_check.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["artifact","pinned","current","equal"])
        writer.writerows((p,x,y,x==y) for p,x,y in rows)
    if not all(x==y for p,x,y in rows):raise ValueError("Frozen bytes changed")
    print(len(rows),"pinned artifacts verified")
if __name__=="__main__":
    with run("verification","frozen-artifacts","v10_n8/baseline.sha256"):
        verify()
