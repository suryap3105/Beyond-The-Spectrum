"""Follow-up documentary, broker and review evidence for the existing physical parents."""
from collections import Counter
from datetime import date, datetime

from .ledger import HERE, FOLLOW, family, read
from .import_reviews import STATUS, RELEASE


def documents(g):
    for n,r in enumerate(read(FOLLOW/"supplemental_references.csv"),2):
        p = r["parent"]
        ref = f"audit/adjudication/supplemental_references.csv#{n}"
        previous = next((d for d in g.docs if d["parent"]==p and d["url"]==r["url"]
                         and d["classification"]==r["classification"]),None)
        if previous:
            g.link(p,ref,"revisits",previous["record_id"],"Same paper and passage. "+r["interpretation"])
            continue
        pub,locator = r["source"].split(" · ",1)
        kind = "follow-up TNS report" if pub.startswith("SCAT") else "paper"
        g.document(p,p+"/followup/document",kind,ref,pub,r["url"],locator,r["classification"],
                   "spectroscopic analysis","Exposure reuse possible. "+r["interpretation"])
    for n,r in enumerate(read(FOLLOW/"archive_reporting_history.csv"),2):
        p = r["parent"]
        ref = f"audit/adjudication/archive_reporting_history.csv#{n}"
        k = g.add(p,p+"/followup/archive/"+r["archive_reporting"],"C","archive chronology",
                  ref,r["utc"]+" / "+r["archive_type"]+" / "+r["origin"],
                  "Archive history may mirror an existing report. No new vote.",url=r["url"])
        for d in g.docs:
            if d["parent"]==p and d["kind"].endswith("TNS report") and d["subtype"]==r["archive_type"]:
                g.link(p,k,"possible_mirror",d["record_id"],"Matching archive type and object only")


def brokers(g):
    for n,r in enumerate(read(FOLLOW/"additional_broker_checks.csv"),2):
        p,z = r["parent"],r["oid"]
        assert float(r["offset_arcsec"]) < 3
        ref = f"audit/adjudication/additional_broker_checks.csv#{n}"
        classifier,label = r["classifier"],r["classification"]
        key = p+"/followup/ALeRCE/"+str(n)
        if classifier=="no result":
            g.add(p,key,"D","empty query",ref,"No probabilities for "+z,
                  "No broker vote.",url=r["url"])
            continue
        eligible = classifier in ("lc_classifier","stamp_classifier") and r["rank"]=="1"
        result = "conditional or lower rank"
        if eligible:
            result = ("image only" if classifier=="stamp_classifier" else
                      "family agreement" if family(label)==family(g.parents[p]["catalogue"]) else
                      "different top class")
        limit = "ZTF model output. Observation and training overlap possible."
        g.add(p,key,"D","ALeRCE "+classifier,ref,label+" / "+result,limit,eligible,r["url"])
        g.link(p,key,"model_input","ZTF/"+z,"Alias and sky position verified")
        g.brokers.append(dict(parent=p,record_id=key,broker=r["broker"],oid=z,alias_source="Archive and position",
             position_offset_arcsec=float(r["offset_arcsec"]),retrieved_utc=r["retrieved"],url=r["url"],
             classifier=classifier,version=r["version"],rank=int(r["rank"]),classification=label,score=r["score"],
             agreement=result,contributes=eligible,provenance="ZTF alert model / "+z,
             publication_reuse="Unknown training overlap.",limitations=limit))


def humans(g):
    rows = read(HERE/"internal_human.csv")
    assert len(rows)==len({r["record_reference"] for r in rows})==52
    assert Counter(r["packet"] for r in rows)=={"A":22,"B":30}
    for r in rows:
        p = r["parent"]
        assert all(v.strip() for v in r.values())
        assert p in g.parents and p not in g.humans
        assert r["source_archive_sha256"]==RELEASE and r["review_status"]==STATUS
        assert r["human_attestation"]=="yes" and r["reviewer_id"]=="Surya"
        assert r["conclusion"]=="Abstain" and r["confidence"]=="Indeterminate"
        assert r["blinded"]==r["original_material_examined"]=="unreported"
        assert date.fromisoformat(r["date"])==datetime.fromisoformat(r["attested_at"]).date()
        ids = r["material_ids"].split("|")
        assert set(ids)=={p+"/file/"+sp for sp,f in g.files.items() if f["parent"]==p and not f["duplicate_of"]}
        assert len(ids)==len(set(ids))
        assert [g.files[k.split("/")[-1]]["sha256"] for k in ids]==r["supporting_evidence"].split("|")
        if p in g.followup:
            work = g.followup[p]
            assert (work["set"],work["human_conclusion"],work["human_review"])==(
                r["packet"],r["conclusion"],STATUS)
        g.humans[p]=r
        source = g.add(p,p+"/masked-assessment","A","AI-assisted masked assessment",r["record_reference"],
                       r["assessment"]+" / "+r["conclusion"],r["limitations"],True)
        for k in ids:
            assert g.records[k]["parent"]==p and g.records[k]["kind"]=="spectrum"
            g.link(p,source,"uses_file",k,"Input to masked assessment")
        key = g.add(p,p+"/human/Surya","E","internal reviewer",r["record_reference"],
                    r["reviewer_id"]+" / "+r["date"]+" / "+r["conclusion"]+" / "+r["confidence"],
                    "Adopted AI-assisted assessment. Blinding and separate direct inspection unreported. "+r["limitations"],True)
        g.link(p,key,"adopted",source,"Personal confirmation on "+r["attested_at"])
        for k in ids:
            g.link(p,key,"assessment_material",k,"Associated spectrum. Direct personal inspection unreported.")
    assert g.humans.keys()=={r["parent"] for r in g.files.values()}
    assert g.followup.keys()<=g.humans.keys()
