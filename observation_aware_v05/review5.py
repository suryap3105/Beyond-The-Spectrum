"""Inventory signatures never supply independent decisions. Append submissions outside this release."""
import sys, csv, argparse
D0=__import__("pathlib").Path(__file__).resolve().parent
V=D0.parent/"observation_aware_v04"
sys.path.insert(0,str(V))
from decisions import *
D=D0
L=D/"ledger"

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def put(p,o):
    with p.open("xb") as f:f.write(encode(o)+b"\n")
def read(p):
    with p.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def table(p,data):
    with p.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n");w.writeheader();w.writerows(data)

def sources():
    files=[D/k for k in ("PLAN.md","REVIEW.md","STATISTICS.md","assistant_reviews.json","external.csv")]
    for key in ("origins","hosts","statistics","challenge","robust","packets","public"):
        files.extend(p for p in (D/key).rglob("*") if p.is_file())
    files.extend(V/k for k in ("manifest.json","ledger/census.json","ledger/snapshot.json","ledger/decisions.json",
                 "ledger/public_key.json","ledger/source_links.json","decisions.py","sign_reader.py"))
    return {p.relative_to(D.parent).as_posix():sha(p) for p in files}

def build(links):
    old=load(V/"ledger/census.json")
    old_sig=authenticate(load(V/"ledger/snapshot.json"),load(V/"ledger/public_key.json")["public_key"])
    require(digest(old)==old_sig["result"]["census_sha256"],"prior inventory mismatch")
    require(load(V/"ledger/decisions.json")==[],"prior decisions require explicit migration")
    hosts={r["parent"]:r for r in load(D/"hosts/graph.json")["events"]}
    cross={r["oid"]:r for r in read(D/"packets/private_crosswalk.csv")}
    require(len(hosts)==len(old)==28 and len(cross)==10,"wrong roster")
    census=[];mapping=[]
    for item in old:
        c=dict(item);name=c["parent"];h=hosts[name]
        c.update(identity_evidence=digest([item,links]),host_keys=h["host_keys"])
        if name in cross:
            r=cross[name]
            c.update(case=r["case"],packet_sha256=r["packet_sha256"],spectrum_present=r["spectrum_present"]=="True")
            if name!="PS1-14qg":
                require(c["case"]==item["case"] and c["packet_sha256"]==item["packet_sha256"],"changed packet")
        require(c["cohort"]=="quarantine" and not c["canonical_host"] and not c["prior_clear"],"unexpected clearance")
        mapping.append(dict(parent=name,case_04=item["case"],case_05=c["case"],readers_required=2 if c["spectrum_present"] else 0,
                             packet_present=name in cross,minimum_met=False))
        census.append(c)
    require(sum(c["spectrum_present"] for c in census)==4,"unexpected reader count")
    return census,mapping

def gates(report):
    reviewed=sum(row["label"] is not None for row in report["rows"])
    return dict(reviewed_labels=reviewed,conditions={
        "spectra":reviewed>=4,"identity":False,"verified_hosts":False,"phase_and_calibration":False,
        "cross_window_independence":False,"independent_statistics":False,"enrollment":False,"cohort_release":False},
        scientific_disposition="withhold",protocol="1.0.2 unapproved",unspecified_minimum=15,training=False,
        eligible=sum(r["eligible"] for r in report["rows"]),V11="closed")
def freeze():
    links=sources();census,mapping=build(links);report=evaluate(census,[],{})
    key=Ed25519PrivateKey.generate()
    L.mkdir()
    put(L/"source_links.json",links);put(L/"census.json",census)
    table(L/"migration.csv",mapping);table(L/"eligibility.csv",report["rows"])
    put(L/"decisions.json",[]);put(L/"gates.json",gates(report))
    put(L/"registry.json",signed(dict(scope="empty inventory only",reviewers={},census_sha256=digest(census)),key))
    put(L/"public_key.json",dict(public_key=public(key),purpose="machine inventory only"))
    put(L/"technical_review.json",signed(dict(role="unblinded assistant",independent=False,
                   votes=0,assessments=load(D/"assistant_reviews.json"),statistics=sha(D/"STATISTICS.md"),
                   host_report=sha(D/"hosts/graph.json"),recommendation="reject current authorization"),key))
    body=dict(version="0.5",source_sha256=digest(links),result=report,independent_approval=False,
              files={p.name:sha(p) for p in L.glob("*")})
    put(L/"snapshot.json",signed(body,key))
def verify():
    key=load(L/"public_key.json")["public_key"]
    snap=authenticate(load(L/"snapshot.json"),key)
    require(all(sha(L/name)==s for name,s in snap["files"].items()),"changed inventory")
    links=sources()
    require(links==load(L/"source_links.json") and digest(links)==snap["source_sha256"],"source mismatch")
    census,_=build(links)
    require(census==load(L/"census.json"),"census mismatch")
    reg=authenticate(load(L/"registry.json"),key)
    require(reg["reviewers"]=={} and reg["census_sha256"]==digest(census),"inventory registry mismatch")
    technical=authenticate(load(L/"technical_review.json"),key)
    require(technical["votes"]==0 and not technical["independent"] and technical["assessments"]==load(D/"assistant_reviews.json"),"review mismatch")
    report=evaluate(census,load(L/"decisions.json"),reg["reviewers"])
    require(report==snap["result"] and gates(report)==load(L/"gates.json"),"replay mismatch")
    return census

def validate_registry(registry,authority,census):
    require(bytes.fromhex(authority)!=bytes.fromhex(load(L/"public_key.json")["public_key"]),"inventory key barred")
    record=authenticate(registry,authority)
    require(set(record)=={"census_sha256","scope","reviewers"} and record["scope"]=="independent spectral intake"
            and record["census_sha256"]==digest(census),"registry scope")
    trust=record["reviewers"];trust_check(trust)
    people=set()
    for name,v in trust.items():
        person=v["person_id"].strip().casefold()
        require(person and person not in people and v["role"]=="spectral","duplicate identity or wrong role")
        require(v.get("blind_verified") is True and v.get("conflict_checked") is True,"reader not screened")
        require(bytes.fromhex(v["public_key"]) not in (bytes.fromhex(authority),bytes.fromhex(load(L/"public_key.json")["public_key"])),
                "custodian or inventory signer cannot read")
        people.add(person)
    require(len(people)>=2,"two independent identities required")
    return trust

def journal(directory,registry,authority,submission=None):
    census=verify()
    trust=validate_registry(registry,authority,census)
    directory=directory.resolve()
    require(not directory.is_relative_to(D) and not directory.is_relative_to(V),"use external journal")
    directory.mkdir(exist_ok=True,parents=True)
    pin=directory/"registry.pin"
    if not pin.exists():
        with pin.open("x",encoding="ascii") as f:f.write(digest([registry,authority]))
    require(pin.read_text()==digest([registry,authority]),"registry changed")
    if submission is not None:return append(directory,submission,trust,census)
    return evaluate(census,[load(p) for p in sorted(directory.glob("*.json"))],trust)

if __name__=="__main__":
    args=sys.argv[1:]
    if args==["freeze"]:freeze()
    elif args==["verify"]:print("Verified",len(verify()),"parents and signed evidence")
    elif len(args) in (4,5) and args[0]=="journal":
        report=journal(Path(args[3]),load(Path(args[2])),args[1],load(Path(args[4])) if len(args)==5 else None)
        print(json.dumps(dict(head=report["journal_head"],decisions=report["decisions"],gates=gates(report)),indent=2))
    else:raise SystemExit("Use verify or journal AUTHORITY_HEX REGISTRY JOURNAL_DIR [SIGNED_RESPONSE]")
