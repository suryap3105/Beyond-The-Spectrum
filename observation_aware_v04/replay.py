"""Replay numeric results from archived data in temporary directories. Preserve the signed journal."""
from pathlib import Path
import subprocess,sys,tempfile,hashlib,argparse,zipfile
D=Path(__file__).resolve().parent
def hashes(path):
    return {f.relative_to(path):hashlib.sha256(f.read_bytes()).hexdigest() for f in path.rglob("*") if f.is_file()}
def run(full=False):
    with tempfile.TemporaryDirectory(prefix="evidence-replay-") as tmp:
        for script,folder in [("search_ib","search"),("evidence","evidence"),("packets","packets"),
                              ("coverage","coverage")]+([("joint","joint")] if full else []):
            temp=Path(tmp)/folder
            subprocess.run([sys.executable,"-B","-X","utf8",str(D/(script+".py")),str(temp)],check=True,stdout=subprocess.DEVNULL)
            old,new=hashes(D/folder),hashes(temp)
            if old!=new:raise ValueError((script,[p for p in set(old)|set(new) if old.get(p)!=new.get(p)]))
            print("Matched",folder,len(old),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    run(parser.parse_args().full)
