"""Verify internal decisions, masked numerical payloads and the portable private kit."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import zipfile

import numpy as np
from .resolve import BASE, BASELINE, HERE, OUT, PRIVATE, S, read, digest

FIRST = PRIVATE / "1_First_reading"
AFTER = PRIVATE / "2_After_reading"
TABLES = """
    additional_broker_checks archive_reporting_history coverage_update hydrogen_window
    narrow_line_checks optical_sensitivity remaining_review resolution_46 spectral_comparisons
    supplemental_inventory supplemental_ngsf supplemental_references supplemental_sage
""".split()


def payload(page, element):
    text = page.read_text(encoding="utf8")
    tag = '<script id="' + element + '" type="application/json">'
    assert text.count(tag) == 1
    return json.loads(text.split(tag)[1].split("</script>")[0])


def check():
    queue = {r["parent"]: r for r in read(BASELINE/"adjudication_queue.csv")}
    old = read(BASELINE/"evidence_assessment_coverage.csv")
    ready = {r["parent"] for r in old if r["ready_for_external_adjudication"]=="True"}
    assert len(ready)==22 and len(ready & queue.keys())==16
    decisions = read(OUT/"resolution_46.csv")
    assert len(decisions)==46 and set(queue)=={r["parent"] for r in decisions}
    assert all(r["catalogue"]==queue[r["parent"]]["catalogue"] and r["review_question"]
               and r["interpretation"] and r["scientific_certification"]=="False"
               and r["human_review"]=="INTERNAL_HUMAN_ASSESSMENT_COMPLETE"
               and r["reviewer"]=="Surya" and r["human_conclusion"]=="Abstain" for r in decisions)
    assert all((r["status"]=="OPEN")== (not r["family"]) for r in decisions)
    assert Counter((r["status"],r["family"]) for r in decisions)=={
        ("SUPPORTED","Ibc"):15, ("SUPPORTED","Ia"):7, ("SUPPORTED","II"):4,
        ("PROVISIONAL","Ibc"):7, ("PROVISIONAL","Ia"):2, ("PROVISIONAL","II"):5, ("OPEN",""):6}
    assert [r for r in decisions if r["status"]!="SUPPORTED"]==read(OUT/"remaining_review.csv")
    assert [r["status"] for r in decisions if r["different_family"]=="True"]==["PROVISIONAL"]*4
    cov = read(OUT/"coverage_update.csv")
    assert {r["parent"] for r in old}=={r["parent"] for r in cov}
    assert len(cov)==257 and all(r["two_or_more"]=="True" for r in cov)
    assert Counter(m for r in cov for m in r["modalities"].split("|"))==dict(A=257,B=52,C=245,D=53,E=52)
    assert sum(r["working_unresolved"]=="True" for r in cov)==20
    assert {r["parent"] for r in cov if r["human_conclusion"]=="Abstain"}==ready|queue.keys()
    assert sum(r["optical_comparison"]=="True" for r in cov)==51
    assert all(set(r["original_modalities"].split("|"))<=set(r["modalities"].split("|")) for r in cov)
    inv = read(OUT/"supplemental_inventory.csv")
    assert Counter(i["role"] for i in inv)==dict(duplicate=2,limited=12,optical=69)
    for i in inv:
        if i["duplicate_of"]:
            target = next(t for t in inv if t["spec"]==i["duplicate_of"])
            assert target["numeric_sha256"]==i["numeric_sha256"] and i["parent"]==target["parent"]
    tests = read(OUT/"optical_sensitivity.csv")
    assert len(tests)==348 and len({(r["spec"],r["z"]) for r in tests})==348
    assert sum(r["nominal"]=="True" for r in tests)==114
    assert sum(r["nominal"]=="True" and bool(r["matches"]) for r in tests)==102
    sage = read(OUT/"supplemental_sage.csv")
    ngsf = read(OUT/"supplemental_ngsf.csv")
    assert {(r["file"]) for r in sage if r["success"]=="False"}=={"61521","83756","79483"}
    top = [r["spec"] for r in ngsf if r["rank"]=="1"]
    assert len(sage)==len(top)==len(set(top))==36 and set(top)=={r["file"] for r in sage}
    assert set(top)<={i["spec"] for i in inv if i["role"]=="optical"}
    spectra = read(OUT/"spectral_comparisons.csv")
    assert len(spectra)==len({r["numeric_sha256"] for r in spectra})==115
    assert len({r["spec"] for r in spectra})==115
    source = {r["spec"]:r for r in inv+read(S/"spectral_file_manifest.csv")+read(S/"supplement.csv")
              if not r["duplicate_of"]}
    key = read(AFTER/"identity_key.csv")
    assert len(key)==115 and {r["spec"] for r in key}==set(source)
    companion = payload(AFTER/"Compare.html","data")
    view = {d["code"]:d for d in companion["rows"]}
    assert len(view)==len(companion["rows"])==52
    assert {r["parent"] for r in key}==ready | queue.keys()
    observed = set()
    for tag, parents, traces in (("A",ready,34),("B",queue.keys()-ready,81)):
        page = FIRST/(tag+"_Review.html")
        raw = page.read_text(encoding="utf8")
        assert not any(p in raw for p in ready | queue.keys())
        assert "https://" not in raw and "sha256" not in raw and "catalogue" not in raw
        content = payload(page,"payload")
        assert set(content)=={"id","cases"} and content["id"]==companion["versions"][tag]
        rows = [r for r in key if r["packet"]==tag]
        assert {r["parent"] for r in rows}==parents and len(rows)==traces
        assert len(content["cases"])==len(parents)
        for case in content["cases"]:
            assert set(case)=={"code","spectra"} and re.fullmatch(tag+"-[0-9A-F]{8}",case["code"])
            match = [r for r in rows if r["code"]==case["code"]]
            d = view[case["code"]]
            assert len(case["spectra"])==len(d["spectra"])==len(match)>0
            for n,(t,k,s) in enumerate(zip(case["spectra"],match,d["spectra"]),1):
                assert set(t)=={"day","band","z","medium","x","y","step","note"}
                assert s["spec"]==k["spec"] and int(k["trace"])==n and k["spec"] not in observed
                assert s["parent"]==k["parent"]==d["item"]["parent"]==source[k["spec"]]["parent"]
                assert s["sha256"]==k["sha256"]==source[k["spec"]]["sha256"]
                a = np.column_stack((t["x"],t["y"])).astype("<f8")
                assert np.isfinite(a).all() and (np.diff(a[:,0])>0).all()
                assert sha256(a.tobytes()).hexdigest()==k["numeric_sha256"]==s["numeric_sha256"]==source[k["spec"]]["numeric_sha256"]
                assert t["z"]==float(s["redshift"])
                observed.add(k["spec"])
    assert observed==set(source)
    print("Verified 46 decisions, 52 masked cases and 115 numerical payloads against their source manifests.")
    files=[OUT/(name+".csv") for name in TABLES]+[OUT/"REVIEW_REPORT.md"]
    assert all(digest(f)==digest(AFTER/f.name) for f in files if f.suffix==".csv")
    for name in ("internal_review_outcomes.csv","adjudication_queue.csv","evidence_modality_summary.csv"):
        assert digest(S/name)==digest(AFTER/name)
        files.append(S/name)
    for link in re.findall(r"\]\(([^)]+)\)",(AFTER/"REVIEW_REPORT.md").read_text(encoding="utf8")):
        assert link.startswith("https://") or (AFTER/link).is_file(), link
    assert all(d["human"]["conclusion"]=="Abstain" and d["human"]["parent"]==d["item"]["parent"]
               for d in view.values())
    inputs = [BASELINE/"adjudication_queue.csv",BASELINE/"evidence_assessment_coverage.csv"]
    inputs += [S/name for name in (
              "object_evidence.csv","spectral_file_manifest.csv","supplement.csv","primary.csv","ngsf.csv",
              "sage_references.csv","ngsf_config.json")]
    report=dict(baseline=BASE, cases=len(decisions), working_status=Counter(r["status"] for r in decisions),
                baseline_sha256={f.as_posix():digest(f) for f in inputs},
                original_ready=len(ready), overlap=len(ready & queue.keys()), personal_review_cases=len(view),
                internal_reviews=52,abstentions=52,working_unresolved=20,
                review_register_sha256=digest(Path("repair/assessment/internal_human.csv")),
                verified_distinct_traces=len(observed), redshift_trials=len(tests), supplemental_sage_matches=33,
                supplemental_ngsf_rankings=len(top), independent_certifications_added=0,
                sha256={f.as_posix():digest(f) for f in sorted(files+[f for f in HERE.iterdir() if f.is_file()])})
    (OUT/"verification.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())
    return files


def package(files):
    members = [PRIVATE/"INTEGRATED_REVIEW.txt",FIRST/"A_Review.html",FIRST/"B_Review.html",
               AFTER/"Compare.html",AFTER/"identity_key.csv"]+[AFTER/f.name for f in files]
    assert all(not f.is_symlink() and f.resolve().is_relative_to(PRIVATE.resolve()) for f in members)
    payloads = {f.relative_to(PRIVATE).as_posix():f.read_bytes() for f in members}
    manifest = "".join(sha256(data).hexdigest()+"  "+name+"\n" for name,data in sorted(payloads.items()))
    payloads["SHA256SUMS.txt"]=manifest.encode()
    output = PRIVATE.parent/"Surya_OANet09_integrated_review.zip"
    with zipfile.ZipFile(output,"w") as archive:
        for name, data in payloads.items():
            archive.writestr(zipfile.ZipInfo(name,date_time=(2026,12,21,0,0,0)),data,zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None and set(archive.namelist())==set(payloads)
        assert all(archive.read(name)==data for name,data in payloads.items())
    output.with_suffix(".zip.sha256").write_bytes((digest(output)+"  "+output.name+"\n").encode())
    print("Verified private ZIP", len(payloads), "entries,",output.stat().st_size,"bytes")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    (PRIVATE/"INTEGRATED_REVIEW.txt").write_bytes((
        "Surya | OANet 0.9 internal evidence review\n\n"
        "Open 2_After_reading/Compare.html to see the 52 confirmed abstentions.\n"
        "The two first-reading files retain their original masked inputs.\n"
        "There are 20 unresolved working families and 45 cases on the stricter review queue.\n"
        "The 20 are included in the 45. See 2_After_reading/REVIEW_REPORT.md for details.\n"
        "Keep the identity key and personal review materials private.\n").encode())
    package(check())
