"""Signed evidence decisions and deterministic eligibility. No model features or score inputs."""
import json,hashlib,re,os,datetime as dt,base64
from pathlib import Path
from collections import defaultdict
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives import serialization

STATES=("screened","identity_verified","label_reviewed","host_reviewed","photometry_reviewed","independent_approved","eligible")
ROLES=("identity","spectral","host","photometry","independent","release")
FAMILIES={"thermonuclear":{"Ia","Iax","Ia_pec"},"core_collapse":{"II","IIb","IIn","Ib","Ib_pec","Ibn","Ib_c","Ic","Ic_pec","Ic_BL"}}
FIELDS={"family":set(FAMILIES)|{"other","uncertain"},"subtype":set.union(*FAMILIES.values())|{"other","uncertain"},
        "hydrogen":{"present","absent","uncertain"},"helium":{"present","absent","uncertain"},
        "phase":{"rising","around_maximum","declining","nebular","unknown"},
        "confidence":{"high","medium","low"},"informative":{"yes","no"}}
ZERO="0"*64

def require(v,msg):
    if not v:raise ValueError(msg)
def encode(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return hashlib.sha256(encode(x)).hexdigest()
def public(key):return key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex()
def signed(obj,key):
    return dict(body=obj,signature=base64.b64encode(key.sign(encode(obj))).decode())
def authenticate(record,pub):
    require(set(record)=={"body","signature"},"invalid envelope")
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub)).verify(base64.b64decode(record["signature"],validate=True),encode(record["body"]))
    return record["body"]

def validate_answers(stage,a):
    require(type(a)==dict,"invalid assessment")
    if stage=="spectral":
        require(set(a)==set(FIELDS)|{"alternatives","rationale"},"incomplete spectral assessment")
        require(all(a[k] in v for k,v in FIELDS.items()),"unknown spectral option")
        require(all(isinstance(a[k],str) and a[k].strip() for k in ["alternatives","rationale"]),"missing evidence")
    else:
        require(stage in ROLES and set(a)=={"decision","receipt_sha256","rationale"},"unexpected decision fields")
        require(a["decision"] in ("approve","reject","unresolved") and isinstance(a["rationale"],str) and a["rationale"].strip(),"incomplete review")
        require(re.fullmatch("[0-9a-f]{64}",a["receipt_sha256"]) and a["receipt_sha256"]!=ZERO,"receipt required")

def trust_check(trust):
    keys=set()
    for name,v in trust.items():
        require(name.strip() and v["role"] in ROLES and v["independence_verified"] is True,"reviewer not authorized")
        pk=bytes.fromhex(v["public_key"])
        require(len(pk)==32 and pk not in keys,"each reader needs a distinct public key")
        keys.add(pk)

def validate_case(c):
    require(set(c)=={"case","parent","cohort","window","prior_clear","identity_evidence","spectrum_present",
       "packet_sha256","host_keys","canonical_host","photometry_compatible","phase_verified","receipts"},"unexpected case field")
    require(all(type(c[k]) is bool for k in ("prior_clear","spectrum_present","photometry_compatible","phase_verified")),"invalid flags")
    require(c["parent"].strip() and c["case"].strip() and c["window"].strip(),"missing identity")
    require(c["cohort"] in ("quarantine","development","qualification","prior"),"invalid use")
    require(re.fullmatch("[0-9a-f]{64}",c["identity_evidence"]) and c["identity_evidence"]!=ZERO,"missing identity evidence")
    require(type(c["host_keys"]) is list and all(type(h) is str for h in c["host_keys"]),"bad hosts")
    require(type(c["receipts"]) is dict and set(c["receipts"])<=set(ROLES)-{"spectral"},"invalid receipts")
    require(re.fullmatch("[0-9a-f]{64}",c["packet_sha256"]) and
            (not c["spectrum_present"] or c["packet_sha256"]!=ZERO),"invalid packet")

def host(h):
    v=re.sub(r"[\s_:.]+","",h.casefold())
    missing={"","unknown","none","na","null","unresolved","?","-","n/a","0","nan","-1",
             "missing","pending","tbd","ambiguous","unverified","unidentified","hostless"}
    return "" if v in missing else v

def membership(cases):
    # Group all supplied aliases transitively. Unknown hosts never acquire unique keys.
    index={};windows=defaultdict(set)
    for c in cases:
        validate_case(c)
        k={host(x) for x in [*c["host_keys"],c["canonical_host"]]}-{""}
        group=set(k)
        for h in k:group.update(index.get(h,set()))
        for h in group:index[h]=group
        for h in k:windows[h].add(c["window"])
    res={}
    for c in cases:
        ks={host(h) for h in c["host_keys"]+[c["canonical_host"]]}-{""}
        pools=set().union(*(index[h] for h in ks))
        used=set().union(*(windows[h] for h in pools))
        res[c["case"]]=dict(collision=len(used)>1,unknown=not bool(host(c["canonical_host"])),windows=sorted(used))
    return res

def review_log(events,trust,census):
    trust_check(trust)
    lookup={c["case"]:c for c in census}
    require(len(lookup)==len(census)==len({c["parent"].strip().casefold() for c in census}),"duplicate case or parent")
    for c in census:validate_case(c)
    prev=ZERO;records=defaultdict(list)
    cohort_hash=digest(census)
    for seq,event in enumerate(events,1):
        require(set(event)=={"seq","prev","signed"} and event["seq"]==seq and event["prev"]==prev,"broken journal chain")
        envelope=event["signed"]
        name=envelope["body"]["reader"]
        require(name in trust,"untrusted reviewer")
        d=authenticate(envelope,trust[name]["public_key"])
        require(set(d)=={"reader","case","stage","answers","utc","evidence_sha256"},"bad signed fields")
        require(dt.datetime.fromisoformat(d["utc"]).utcoffset()==dt.timedelta(0),"UTC required")
        case=d["case"];stage=d["stage"]
        require(case in lookup and trust[name]["role"]==stage,"wrong case or role")
        c=lookup[case]
        validate_answers(stage,d["answers"])
        expected=binding(c,stage,records[case],cohort_hash)
        require(d["evidence_sha256"]==expected,"stale evidence")
        if stage=="spectral":require(c["spectrum_present"],"no transient spectrum")
        else:require(c["receipts"].get(stage)==d["answers"]["receipt_sha256"],"unlinked receipt")
        require(all(digest(x)!=digest(d) for x in records[case]),"replayed signature")
        records[case].append(d)
        prev=digest(event)
    return records,prev

def binding(c,stage,records,cohort_hash):
    if stage=="spectral":return c["packet_sha256"]
    # Adding or removing another parent can change cross-window linkage. Require fresh sign-off.
    if stage in ("independent","release"):return digest([cohort_hash,c,records])
    return digest(c)

def agreement(reads):
    if len({r["reader"] for r in reads})<2:return None
    groups=set()
    for r in reads:
        a=r["answers"]
        if (a["confidence"]=="low" or a["informative"]!="yes" or a["phase"]=="unknown" or
            a["alternatives"].strip().lower()!="none" or a["subtype"] not in FAMILIES.get(a["family"],set()) or
            "uncertain" in (a["hydrogen"],a["helium"])):return None
        groups.add(tuple(a[k] for k in ("family","subtype","hydrogen","helium","phase")))
    if len(groups)!=1:return None
    _,label,h,he,_=groups.pop()
    if label in ("Ib","Ic") and (h!="absent" or he!=("present" if label=="Ib" else "absent")):return None
    return label if label!="Ib_c" else None

def evaluate(census,events,trust):
    entries,head=review_log(events,trust,census)
    blocks=membership(census)
    results=[]
    for c in census:
        k=c["case"];reviews=entries[k];block=blocks[k]
        by=lambda stage:[r for r in reviews if r["stage"]==stage]
        def approved(stage):
            records=by(stage)
            return bool(records) and all(r["answers"]["decision"]=="approve" for r in records)
        label=agreement(by("spectral"))
        base=[r for r in reviews if r["stage"] not in ("independent","release")]
        independent=approved("independent") and reviews[:len(base)]==base
        release=approved("release") and all(r["stage"]=="release" for r in reviews[len(base)+len(by("independent")):])
        stages=[c["prior_clear"] and approved("identity"),label is not None,
              not block["unknown"] and not block["collision"] and approved("host"),
              c["photometry_compatible"] and c["phase_verified"] and approved("photometry"),
              independent,c["cohort"]=="development" and release]
        i=next((n for n,ok in enumerate(stages) if not ok),6)
        results.append(dict(case=k,parent=c["parent"],state=STATES[i],label=label,decisions=len(reviews),
                       eligible=i==6,cohort=c["cohort"],next_required=ROLES[i] if i<6 else None,**block))
    return dict(census_sha256=digest(census),journal_head=head,decisions=len(events),rows=results)

def append(directory,submission,trust,census):
    # The journal is separate from the immutable packet snapshot. Exclusive creation resolves racing writers.
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    events=[json.loads(f.read_bytes()) for f in sorted(directory.glob("*.json"))]
    _,previous=review_log(events,trust,census)
    item={"seq":len(events)+1,"prev":previous,"signed":submission}
    result=evaluate(census,events+[item],trust)
    with (directory/f"{len(events)+1:08}.json").open("xb") as f:f.write(encode(item)+b"\n")
    return result
