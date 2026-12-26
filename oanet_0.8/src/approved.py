from common import *
import hashlib
PLAN="preregistration/PREREG_0.8_G4_v2.md"
def approved():
    registered("preregistration/2026-12-20_G4_GO.md")
    registered(PLAN)
    raw=Path(PLAN).read_bytes()
    if hashlib.sha256(raw).hexdigest()!="857cc019fae0734e3510532c18b484b8f3f6af81c698ed5407097fbe581c28cf":raise ValueError("G4 amendment changed")
    for f in ("src/g4_amendment.py","configs/G4_v2.json","preregistration/PREREG_0.8.md"):
        if hashlib.sha256(Path(f).read_bytes()).hexdigest().encode() not in raw:raise ValueError(f)
    if not Path("preregistration/FINAL_LOCK.json").exists():raise ValueError("Missing receipt")
