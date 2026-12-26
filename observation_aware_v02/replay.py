"""Recompute in fresh storage from local pinned inputs, checking each dependency before reuse."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

D = Path(__file__).resolve().parent
Q = "qualification_audit/"


def content(path):
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


def compare(out, saved, stage):
    for p in sorted(out.iterdir()):
        ref = saved/p.name
        if p.name == "identity_lock.json":
            # Gzip embeds a creation time. Each lock must bind its own compressed stream.
            import hashlib
            for f in (p,ref):
                rec = json.loads(f.read_text())
                assert sorted(rec) == ["identities.csv","matches.csv.gz","registry.csv","registry_hashes.json"]
                assert all(hashlib.sha256((f.parent/k).read_bytes()).hexdigest()==v for k,v in rec.items())
        elif p.name == "access.json":
            # LOSS was added after the original bank receipt.
            a,b = [json.loads(f.read_text()) for f in (p,ref)]
            for name in ["loss2022.tgz","loss_supplement.pdf"]:
                a["files"].pop(name)
            assert a == b, "Request or source checksum changed"
        elif content(p) != content(ref):
            raise ValueError(f"Replay differs for {ref}")
    if stage != "qualification_audit":
        assert {p.name for p in out.iterdir()} == {p.name for p in saved.iterdir()}
    else:
        assert {p.name for p in out.iterdir()} == {"conventions.csv","host_bounds.csv","rank_checks.csv"}


def run(pdf_python):
    env = {**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    stages = [("screen","identity"),("bank","bank"),("paired","paired"),("supplement","supplement"),
              ("resolve","resolution"),("ledger","ledger"),("loss_photometry","photometry"),("native_views","native"),
              (Q+"check","qualification_audit"),(Q+"boundary",Q+"boundary"),(Q+"windows",Q+"windows"),
              (Q+"stress",Q+"results"),(Q+"stress",Q+"conditioned"),(Q+"floors",Q+"floors")]
    with tempfile.TemporaryDirectory(prefix="oanet-replay-") as temp:
        for i,(script,stage) in enumerate(stages):
            folder = Path(temp)/str(i)
            interpreter = pdf_python if stage=="photometry" else sys.executable
            cmd = [interpreter,"-B","-X","utf8",str(D/(script+".py")),str(folder)]
            if stage.endswith("conditioned"):
                cmd.append("--conditioned")
            print(f"Replaying {stage}", flush=True)
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,env=env,cwd=D.parent)
            compare(folder,D/stage,stage)
            print(f"Matched {stage}",flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--pdf-python",default=sys.executable)
    run(parser.parse_args().pdf_python)
