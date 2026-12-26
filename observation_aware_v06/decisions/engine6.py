"""Custodian-signed registry and receipt journal. Only an explicitly released separate development census can progress."""
from core6 import *
sys.path.insert(0,str(W))
import decisions as old
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
ANCHORS={W:"5fa5f33346b1e0deaef0967a3b58ad66dcf5f3fc350b169179231e77b3d6cc7a",
 V:"49ef1e53a280ee6a1bba25f334a62f62ede3cf9525be90bbdd59f05536196311"}
ROLES=("identity","spectral","adjudication","host","photometry","phase","dependence","statistics","recruitment","independent","release")
def upstream():
    for folder,pub in ANCHORS.items():
        snap=old.authenticate(read(folder/"ledger/snapshot.json"),pub)
        for file,h in snap["files"].items():require(sha(folder/"ledger"/file)==h,file)
        require(not snap.get("independent_approval") and not snap.get("training_authorized"),"prior authorization")
    require(not read(V/"ledger/decisions.json"),"pending migration")
def trust(signed,authority,cohort):
    forbidden={bytes.fromhex(k) for k in ANCHORS.values()}
    forbidden.add(bytes.fromhex("8a63e603a7fc7798142f94cb5f7a7a024e2359d85889d35c29a323624a57696e"))
    if (D/"ledger/public_key.json").exists():forbidden.add(bytes.fromhex(read(D/"ledger/public_key.json")["public_key"]))
    ca=bytes.fromhex(authority);require(ca not in forbidden,"local authority barred")
    b=old.authenticate(signed,authority)
    require(set(b)=={"scope","cohort","custodian","people"} and b["scope"]=="0.6 human review" and b["cohort"]==cohort,"wrong census")
    require(isinstance(b["custodian"],str) and clean(b["custodian"]),"missing custodian")
    ids={clean(b["custodian"])};forbidden.add(ca)
    for k,r in b["people"].items():
        person=clean(r["person_id"]);pk=bytes.fromhex(r["public_key"])
        require(isinstance(r["person_id"],str) and person and person not in ids and len(pk)==32 and pk not in forbidden and k.strip(),"non-independent signer")
        require(r["role"] in ROLES and all(r[s] is True for s in ("human","conflict_checked","independent")),"unverified reader")
        if r["role"]=="spectral":require(r["blind"] is True,"unblinded")
        forbidden.add(pk);ids.add(person)
    return b["people"]

def apply(context,events,registry,authority):
    cohort=digest(context)
    persons=trust(registry,authority,cohort)
    by_id={c["case"]:c for c in context["parents"]}
    require(len(by_id)==len(context["parents"])==len({clean(c["parent"]) for c in by_id.values()}),"repeated parent")
    log=defaultdict(list);prev=old.ZERO;seen=set()
    for i,event in enumerate(events):
        receipt=old.authenticate(event,authority)
        require(set(receipt)=={"seq","prev","cohort","response","registry"} and type(receipt["seq"])==int and receipt["seq"]==i+1 and receipt["prev"]==prev and
                receipt["cohort"]==cohort and receipt["registry"]==digest(registry),"stale chain")
        submission=receipt["response"];who=submission["body"]["reader"]
        d=old.authenticate(submission,persons[who]["public_key"])
        require(set(d)=={"case","reader","stage","utc","answers","evidence_sha256"} and digest(d) not in seen,"invalid or repeated response")
        require(dt.datetime.fromisoformat(d["utc"]).utcoffset()==dt.timedelta(0),"UTC required")
        seen.add(digest(d));role=persons[who]["role"];case=d["case"];c=by_id[case];a=d["answers"]
        require(role==d["stage"],"role mismatch")
        if role=="spectral":
            old.validate_answers(role,a)
            require(c["packet"]!=old.ZERO and c["spectrum"] is True and d["evidence_sha256"]==c["packet"],"wrong spectrum")
        else:
            require(set(a)=={"decision","rationale","receipt_sha256"} and a["decision"] in ("approve","reject","unresolved") and
                a["rationale"].strip() and re.fullmatch("[0-9a-f]{64}",a["receipt_sha256"]) and
                a["receipt_sha256"]!=old.ZERO and a["receipt_sha256"]==c["receipts"].get(role),"missing source receipt")
            require(d["evidence_sha256"]==digest([cohort,c,log[case]]),"old review")
        log[case].append(d);prev=digest(event)
    return dict(head=prev,count=len(events),cohort=cohort,results=[evaluate(c,log[c["case"]],context) for c in by_id.values()])

def evaluate(c,reviews,context):
    def approved(role):
        r=[x for x in reviews if x["stage"]==role]
        return bool(r) and all(x["answers"]["decision"]=="approve" for x in r)
    stages=[x["stage"] for x in reviews]
    def after(role,requires):
        return bool(role in stages and all(s in stages and max(i for i,t in enumerate(stages) if t==s)<stages.index(role) for s in requires))
    reads=[e for e in reviews if e["stage"]=="spectral"]
    label=old.agreement(reads)
    ident=approved("identity") and c["prior_clear"] is True
    label_ok=label is not None and c["spectrum"] is True and approved("adjudication") and after("adjudication",["spectral"])
    canon=old.host(c["canonical_host"])
    host=(approved("host") and c["host_verified"] is True and bool(canon) and
          not canon.startswith(("singleton","unknown","unresolved","hostless")) and
          c["canonical_host"] in c["proposals"] and c["collision"] is False)
    photo=approved("photometry") and c["native_calibrated"] is True
    phase=approved("phase") and c["phase"] is True
    dep=(approved("dependence") and c["partition_verified"] is True and host and context["regime"]==context["locked_regime"]
         and context["stable"] is True)
    intact=c["provenance"] is True
    stats=approved("statistics") and context["statistics"] is True
    accrual=approved("recruitment") and context["recruitment"] is True
    ind=approved("independent") and after("independent",ROLES[:-2])
    auth=approved("release") and after("release",["independent"]) and context["purpose"]=="development" and c["intended_use"]=="development"
    checks=dict(identity=ident,label=label_ok,host=host,photometry=photo,phase=phase,independence=dep,provenance=intact,
                statistical_review=stats,recruitment=accrual,approval=ind,authorization=auth)
    steps=[ident and intact,label_ok,host,photo and phase,ind and dep and stats and accrual,auth]
    j=next((j for j,ok in enumerate(steps) if not ok),6)
    return dict(parent=c["parent"],state=old.STATES[j],eligible=j==6,**checks)

def context():
    census=read(I/"v06_census.json")
    original={r["parent"]:r for r in parents()}
    available={r["case"]:r for r in rows(D/"spectra/curator.csv")}
    require(set(available)=={r["case"] for r in original.values() if r["spectrum_present"] is True},"reader inventory")
    hosts={r["parent"]:r for r in rows(D/"hosts/register.csv")}
    graph={r["parent"]:r for r in rows(D/"dependence/decision.csv")}
    claims={}
    for sub in ("identity","spectra","photometry","hosts","dependence","recruitment","statistics","decisions"):
        for p in sorted((D/sub).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:claims[p.relative_to(D).as_posix()]=sha(p)
    data=[]
    for c in census:
        n=c["parent_id"]
        upstream_case=original[n]
        require(c["case"]==upstream_case["case"] and c["packet_sha256"]==upstream_case["packet_sha256"]
                and digest(upstream_case)==c["prior_hash"],"prior case binding")
        packet=available.get(c["case"])
        if packet:
            require(packet["parent"]==n and packet["packet_sha256"]==c["packet_sha256"]!=old.ZERO and
                    packet["reader_file"]==c["case"]+".zip" and sha(D/"spectra"/packet["reader_file"])==packet["archive_sha256"],
                    "reader packet binding")
        for f in c["source_records"]:require(sha(R/f["path"])==f["sha256"],"changed source")
        data.append(dict(parent=n,case=c["case"],packet=c["packet_sha256"] if packet else old.ZERO,spectrum=bool(packet),
             intended_use=c["intended_use"],prior_clear=False,host_verified=False,canonical_host=hosts[n]["canonical"],
             proposals=hosts[n]["proposals"].split("|"),
             collision=graph[n]["collision"]=="True",native_calibrated=False,phase=False,partition_verified=False,
             provenance=True,receipts={}))
    return dict(parents=data,census=digest(census),claims=digest(claims),purpose="quarantine",
                regime="historical",locked_regime="historical",stable=False,statistics=False,recruitment=False)

def closeout(out):
    import cryptography
    upstream()
    ctx=context();out.mkdir(exist_ok=True)
    inventory=Ed25519PrivateKey.generate()
    pub=old.public(inventory)
    result=[evaluate(c,[],ctx) for c in ctx["parents"]]
    require(len(result)==28 and not any(a["eligible"] for a in result),"unauthorized")
    save(out/"eligibility.csv",result)
    dump(out/"journal.json",[]);dump(out/"context.json",ctx)
    dump(out/"public_key.json",dict(public_key=pub,purpose="automated inventory only"))
    body=dict(action="withhold",reason="open identity, reader, host, phase, linkage, statistical and enrollment gates",
              independent=False,training=False,V11=False,protocol="1.0.2 unapproved",cryptography=cryptography.__version__,
              python=sys.version,context=digest(ctx),results=digest(result),files={p.name:sha(p) for p in sorted(out.iterdir())})
    dump(out/"snapshot.json",old.signed(body,inventory))
def verify():
    upstream()
    folder=D/"ledger"
    b=old.authenticate(read(folder/"snapshot.json"),read(folder/"public_key.json")["public_key"])
    for p,h in b["files"].items():require(sha(folder/p)==h,p)
    ctx=context()
    require(digest(ctx)==b["context"] and ctx==read(folder/"context.json") and not read(folder/"journal.json"),"inventory mismatch")
    require(b["results"]==digest([evaluate(c,[],ctx) for c in ctx["parents"]]) and all(b[k] is False for k in ("training","V11","independent"))
            and b["protocol"]=="1.0.2 unapproved" and b["action"]=="withhold","invalid decision")
    print("Verified historical signatures and 0.6 inventory")
    return ctx
