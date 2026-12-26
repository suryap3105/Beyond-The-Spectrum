"""Create a separate private amendment for local use. Keep prior packages intact."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .ledger import S, HERE, sha
from .__main__ import build


def main():
    destination=Path("output/OANet09_evidence_reviewed.zip")
    manifest=json.loads((S/"assessment_inputs.json").read_bytes())
    members={Path(k) for k in manifest["inputs"]}
    members.update([S/"reconciliation_report.md", S/"classification_conflicts.csv", HERE/"README.md"])
    members.add(Path("audit/adjudication/spectral_comparisons.csv"))
    with tempfile.TemporaryDirectory() as folder:
        build(Path(folder))
        for page in Path(folder).iterdir():
            assert sha(page)==sha(S/page.name),page
            members.add(S/page.name)
    assert all((not p.is_absolute()) and ".." not in p.parts and p.suffix in
               {".md",".csv",".py",".html",".json",".cjs",".jsonl"} for p in members)
    hashes={p.as_posix():sha(p) for p in sorted(members)}
    with ZipFile(destination,"w",compression=ZIP_DEFLATED) as z:
        def add(name, data):
            info = ZipInfo(name, date_time=(2026,12,21,0,0,0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info,data,compress_type=ZIP_DEFLATED)
        for name in hashes:
            add(name,Path(name).read_bytes())
        add("SHA256SUMS.txt","".join(v+"  "+k+"\n" for k,v in hashes.items()))
    with tempfile.TemporaryDirectory() as target,ZipFile(destination) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(hashes)|{"SHA256SUMS.txt"}
        z.extractall(target)
        for name,digest in hashes.items():
            assert sha(Path(target)/name)==digest
        subprocess.run([sys.executable,"-B","-m","unittest","repair.assessment.tests"],cwd=target,check=True)
        subprocess.run(["node","repair/assessment/test_explorer.cjs"],cwd=target,check=True)
    digest=sha(destination)
    destination.with_suffix(".sha256").write_bytes((digest+"  "+destination.name+"\n").encode())
    print(destination, len(hashes), "files checked", digest)


if __name__=="__main__":
    main()
