"""Assemble the G4 record from its dated draft, numerical supplement and lock receipt."""
from common import *
import hashlib
import pandas as pd

def build():
    base=Path("preregistration/PREREG_0.8.md")
    receipt=json.loads(Path("preregistration/FINAL_LOCK.json").read_text())
    draft=git("show","6efbc93:preregistration/PREREG_0.8.md")
    details=Path("preregistration/2026-12-20_numerical.md").read_text(encoding="utf8")
    audit=pd.read_csv(OUT/"rolling_audit.csv")
    if not (audit.shared_pids.eq(0)&audit.shared_parents.eq(0)).all():raise RuntimeError("Split audit failed")
    rule=draft[draft.index("## Population"):]
    rule=rule.replace("G3 proposal only.","Approved at G3.").replace("After explicit G3 approval only, produce","The approved lock procedure produces").replace("must be fixed and versioned before G4.","are fixed in the numerical specification below.")
    body=f"""# OANet 0.8 evaluation plan

Surya · 20 December 2026 UTC · G3 approved · G4 approval required

This is the pre-scoring protocol for the retrospective study. It incorporates the [author decision](2026-12-20_G3.md), the earlier draft in commit 6efbc93 and the [dated numerical specification](2026-12-20_numerical.md). No decision rule has changed since the draft. Preserve this version. Any amendment must be separately dated and both rules reported. Historical analyses were exploratory and used separate registrations.

## Lock receipt

The window contains {receipt['parent_count']} unique parents including {receipt['Ibc']} Ibc. Of these, {receipt['registry_only']} have registry-only exposure. The approved screen excludes previous model, acquisition and roster matches and ambiguous proximity matches. The partial later year is unused. The lock receipt is [here](FINAL_LOCK.json). Hashes were computed as the artifacts were created. The ID file and sealed photometry are local and excluded from Git. Access discipline is procedural. An open filesystem cannot attest that no outside process read the files.

ID-list SHA-256 `{receipt['ids_sha256']}`

## Rolling split counts

{md(audit[['validate','train','train_Ibc','embargo','validation','Ibc','HB_clear','HB_clear_Ibc','shared_parents','shared_pids']])}

HB_clear excludes original training and selection manifests, before native support checks. See the [split report](../results/protocol_audit.md). Early folds with few positives constrain interpretation. No ranking is reported for a single-class comparison.

{rule}

---

{details}
"""
    if base.read_text(encoding="utf8").strip() not in (draft.strip(),body.strip()):
        raise ValueError("Unexpected content. Keep original and write an amendment.")
    write(base,body)
    digest=hashlib.sha256(base.read_bytes()).hexdigest()
    write(base.with_suffix(".sha256"),digest+"  "+base.name)
    print("G4 proposal",digest)

if __name__=="__main__":
    with run(4,"4.4","preregistration/2026-12-20_numerical.md"):
        build()
