"""G3-only, single-use partitioning operation. Never reads a sealed artifact."""
from common import *
import hashlib,tempfile
import pandas as pd
from protocol import split_plan

DATA=ROOT/"data/processed"
PLAN="preregistration/2026-12-20_G3.md"
RECEIPT=ROOT/"preregistration/FINAL_LOCK.json"
IDS=DATA/"FINAL_TEST_IDS.txt"
SEALED=DATA/"sealed.parquet"
DEV=DATA/"development.parquet"
def digest(b):return hashlib.sha256(b).hexdigest()
def lock():
    if any(p.exists() for p in (IDS,SEALED,DEV,RECEIPT,DATA/"lock_started")):
        raise RuntimeError("Existing or interrupted lock. Do not repeat.")
    if not sys.argv[1:]==["--approved-G3-2024-25"]:raise ValueError("An explicit G3 decision is required")
    registered(PLAN)
    registered("src/lock.py")
    registered("src/protocol.py")
    replay=json.loads((OUT/"reproduction.json").read_text())
    if replay["different"]:raise ValueError("Resolve discrepancies before lock")
    source=DATA/"screened.parquet"
    hashes=pd.read_csv(OUT/"reproduction.csv").set_index("artifact")
    src_hash=digest(source.read_bytes())
    if src_hash!=hashes.loc["data/processed/screened.parquet","replay_sha256"]:raise ValueError("Screen changed")
    data=pd.read_parquet(source)
    d,f=split_plan(data)
    train=data[data.oid.isin(d)].copy()
    final=data[data.oid.isin(f)].copy()
    if not set(train.parent).isdisjoint(final.parent):raise ValueError("Shared identity")
    if not (train.peak_year.le(2023).all() and train.tns_match.all()):raise ValueError("Development selection")
    audit=final.drop_duplicates("oid")
    if not (audit.peak_year.between(2024,2025)&audit.tns_match&~audit.model_screen&~audit.near_record).all():
        raise ValueError("Window screen mismatch")
    counts=[len(f),int(audit.family.eq("Ibc").sum()),int(audit.registry_screen.sum()),int((audit.family.eq("Ibc")&audit.registry_screen).sum())]
    if counts!=[956,37,28,28]:raise ValueError("Pre-lock census mismatch")
    if not data.type.isin(["SN Ib","SN Ic","SN Ic-BL","SN Ib/c"]).eq(data.family.eq("Ibc")).all():
        raise ValueError("Endpoint changed")
    payload=("\n".join(f)+"\n").encode("utf8")
    receipt=dict(author="Surya",gate=PLAN,utc=now(),commit=git("rev-parse","HEAD"),source_sha256=src_hash,
            ids_sha256=digest(payload),years=[2024,2025],parent_count=counts[0],Ibc=counts[1],
            registry_only=counts[2],development_parents=len(d),discarded=data.oid.nunique()-len(f)-len(d),
            shared_parents=0,shared_ids=0,development_end=2023,metrics_run=False)
    # Complete all in-memory checks and serialization before the exclusive start marker.
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        temp=Path(tmp)
        train.to_parquet(temp/DEV.name,index=False)
        final.to_parquet(temp/SEALED.name,index=False)
        (temp/IDS.name).write_bytes(payload)
        receipt["sealed_sha256"]=digest((temp/SEALED.name).read_bytes())
        receipt["development_sha256"]=digest((temp/DEV.name).read_bytes())
        with (DATA/"lock_started").open("x",encoding="utf8") as marker:
            marker.write(receipt["utc"])
        for file in (DEV,SEALED,IDS):
            (temp/file.name).rename(file)
        write(RECEIPT,json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))

if __name__=="__main__":
    with run(4,"4.1",PLAN):
        lock()
