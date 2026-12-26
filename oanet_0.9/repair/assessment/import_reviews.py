"""Validate the local, attested review release. Never import drafts or infer a human vote."""
from collections import defaultdict
from hashlib import sha256
from zipfile import ZipFile
from pathlib import Path
import csv
import io
import json
import struct

from .ledger import HERE, S, read, sha, write

ROOT = Path("output/private_review")
PRIVATE = ROOT/"Surya_2026_12"
SOURCE = ROOT/"OANet_masked_spectrum_reviews_Surya_reviewed.zip"
RELEASE = "a26e804f9293ca215ecee0718c462dbf63ac8e6e1a7e27612b79a56ae4a0e732"
STATUS = "INTERNAL_HUMAN_ASSESSMENT_COMPLETE"


def payload(text, name):
    marker = '<script id="'+name+'" type="application/json">'
    assert text.count(marker) == 1
    return json.loads(text.split(marker)[1].split("</script>")[0])


def collect():
    if not __debug__:
        raise RuntimeError("The importer requires validation enabled")
    assert sha(SOURCE) == RELEASE
    key = defaultdict(list)
    for r in read(PRIVATE/"2_After_reading/identity_key.csv"):
        key[r["code"]].append(r)
    sources = read(S/"spectral_file_manifest.csv")+read(S/"supplement.csv")
    sources += read("audit/adjudication/supplemental_inventory.csv")
    actual = {r["spec"]: r for r in sources if not r["duplicate_of"]}
    seen, parents, rows = set(), set(), []
    with ZipFile(SOURCE) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert len(z.namelist()) == 8 and z.testzip() is None
        assert manifest["status"] == STATUS and manifest["human_attestation"] is True
        assert manifest["recorded_cases"] == manifest["abstentions"] == 52
        for r in manifest["files"]:
            buf = z.read(r["path"])
            assert len(buf) == r["size_bytes"] and sha256(buf).hexdigest() == r["sha256"]
        for tag,n,t in (("A",22,34),("B",30,81)):
            name = tag+"_Review_Surya_reviewed"
            doc = json.loads(z.read(name+".json"))
            html = z.read(name+".html").decode("utf8")
            packet = payload(html,"payload")
            table = list(csv.DictReader(io.StringIO(z.read(name+".csv").decode("utf-8-sig"))))
            assert doc == payload(html,"review-data")
            assert packet == payload((PRIVATE/"1_First_reading"/(tag+"_Review.html")).read_text(encoding="utf8"),"payload")
            assert packet["id"] == doc["packet"] and doc["review_status"] == STATUS
            assert len(doc["notes"]) == len(table) == len(packet["cases"]) == n
            assert sum(len(c["spectra"]) for c in packet["cases"]) == t
            assert doc["reviewer"] == "Surya" and doc["human_attestation"] is True
            assert not any(doc[k] for k in ("independent_review","requires_surya_confirmation",
                                             "qualified_human_review_complete","independent_classification_certified"))
            for case, export in zip(packet["cases"],table,strict=True):
                code = case["code"]
                v = doc["notes"][code]
                links = key.pop(code)
                p = links[0]["parent"]
                assert export["code"] == code and p not in parents
                parents.add(p)
                assert v["review_status"] == export["review_status"] == STATUS
                assert v["reviewer"] == export["reviewer"] == doc["reviewer"]
                assert v["done"] is v["recorded"] is v["human_attestation"] is True
                assert v["requires_surya_confirmation"] is v["independent_review"] is False
                assert export["recorded"] == export["human_attestation"] == "True"
                assert v["family"] == export["family"] == "Abstain"
                assert v["reason"] == export["reason"] and v["limits"] == export["limitations"]
                assert v["confidence"] == export["confidence"] == "Indeterminate"
                assert v["date"] == doc["review_date"] == export["review_date"]
                assert v["attestation_recorded_at"] == manifest["attestation_recorded_at"]
                assert v["masked_packet_only"] is True and v["masked"] is False
                assert v["inspected"] == list(range(len(links)))
                assert export["inspected_traces"] == "|".join(str(i+1) for i in v["inspected"])
                for j,(k,trace) in enumerate(zip(links,case["spectra"],strict=True),1):
                    sp = k["spec"]
                    assert k["packet"] == tag and int(k["trace"]) == j and sp not in seen
                    seen.add(sp)
                    assert actual[sp]["parent"] == k["parent"] == p and actual[sp]["sha256"] == k["sha256"]
                    pairs = zip(trace["x"],trace["y"],strict=True)
                    digest = sha256(b"".join(struct.pack("<dd",x,y) for x,y in pairs)).hexdigest()
                    assert digest == actual[sp]["numeric_sha256"] == k["numeric_sha256"]
                # Map the adopted assessment, without publishing masked identifiers or attributing
                # a separate personal inspection of all files to the reviewer.
                fingerprint = sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                rows.append(dict(parent=p,reviewer_id=v["reviewer"],
                    material_ids="|".join(p+"/file/"+k["spec"] for k in links),
                    assessment=v["reason"],conclusion=v["family"],
                    supporting_evidence="|".join(k["sha256"] for k in links),date=v["date"],
                    limitations=v["limits"],blinded="unreported",original_material_examined="unreported",
                    record_reference="sha256/"+fingerprint,packet=tag,confidence=v["confidence"],
                    prior_familiarity=v["knowledge"],assessment_source=v["assessment_source"],
                    attested_at=v["attestation_recorded_at"],review_status=v["review_status"],
                    human_attestation="yes",source_archive_sha256=RELEASE))
    assert not key and len(parents) == 52 and seen == actual.keys() and len(seen) == 115
    return sorted(rows,key=lambda r:r["parent"])


if __name__ == "__main__":
    rows = collect()
    current = read(HERE/"internal_human.csv")
    if current and current != rows:
        raise ValueError("Review register has other entries. Reconcile before replacing.")
    write(HERE,"internal_human.csv",rows)
    print("Validated 52 confirmed abstentions and 115 spectral payloads.")
