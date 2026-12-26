"""Verify the local release, all sources, and portable archives offline. Do not edit an existing release."""
from core6 import *
import zipfile,sqlite3,ast
PUBLIC="fd6d8d51f135db0ac4de7938c95163b6c37b8483ad688d965c6ec4ae7d2d54e3"
def packages():
    q=R/"v10_n8_qualification_102"
    files=[D/"reports/statistical_review.md",D/"PLAN.md",D/"tests/protocol.py",
           V/"stats5.py",V/"PLAN.md",V/"statistics/ranks.csv",
           *[q/name for name in read(q/"manifest.json")],q/"manifest.json",q/"RELEASE.sha256",
           *(D/"statistics").glob("*.py"),*(D/"statistics/certified").glob("*")]
    return {D/"reports/qualification_review.zip":{p.relative_to(R).as_posix():p for p in files},
            D/"blinded_packets.zip":{r["reader_file"]:D/"spectra"/r["reader_file"] for r in rows(D/"spectra/curator.csv")}}

def archive(files):
    s=io.BytesIO()
    with zipfile.ZipFile(s,"w") as z:
        for name,path in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name),path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    return s.getvalue()

def inventory():
    files={}
    for p in sorted(D.rglob("*")):
        if "__pycache__" in p.parts or p in (D/"manifest.json",D/"RELEASE.sha256"):continue
        require(not p.is_symlink() and p.resolve().is_relative_to(D),"external release file")
        if p.is_file():
            files[p.relative_to(D).as_posix()]=sha(p)
            if p.suffix==".py":ast.parse(p.read_text(encoding="utf-8"))
            if p.suffix==".md":
                for link in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf-8")):
                    if not link.startswith(("https://","http://","#")):
                        require((p.parent/link.split("#")[0]).exists(),link)
    return files

def verify(mode):
    check()
    require(read(D/"ledger/public_key.json")["public_key"]==PUBLIC,"wrong inventory key")
    for s in rows(D/"recruitment/source_index.csv"):require(sha(R/s["path"])==s["sha256"],s["path"])
    for name,h in read(I/"upstream.json")["benchmark"].items():require(sha(R/"v10_n8/results"/name)==h,name)
    db=sqlite3.connect((D/"decisions/evidence.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        require(db.execute("PRAGMA integrity_check").fetchone()==("ok",) and not db.execute("PRAGMA foreign_key_check").fetchall(),"damaged evidence graph")
        hashes={}
        for name,h in db.execute("SELECT DISTINCT path,sha256 FROM source"):
            if name not in hashes:hashes[name]=sha(R/name)
            require(hashes[name]==h,name)
    finally:db.close()
    for path,files in packages().items():
        if mode=="pack":
            with path.open("xb") as stream:stream.write(archive(files))
        with zipfile.ZipFile(path) as z:
            require(sorted(z.namelist())==sorted(files),"archive inventory")
            for name,p in files.items():require(z.read(name)==p.read_bytes(),name)
    if mode=="pack":
        print("Checked both archives against source bytes")
        return
    files=inventory()
    manifest=D/"manifest.json";seal=D/"RELEASE.sha256"
    if mode=="seal":
        dump(manifest,files)
        with seal.open("x",encoding="ascii",newline="\n") as f:f.write(sha(manifest)+"\n")
    require(sha(manifest)==seal.read_text().strip() and files==read(manifest),"release changed")
    print("Verified",len(files),"files",sha(manifest))
if __name__=="__main__":
    arg=sys.argv[1:]
    if arg not in ([],["seal"],["pack"]):raise SystemExit("verify6.py [pack|seal]")
    verify(arg[0] if arg else "verify")
