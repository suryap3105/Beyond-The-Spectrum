"""Single prospective replication. Separate future registration, scoring and unblinding."""
from common7 import *
import argparse, re, time
from scipy.spatial import cKDTree
from scipy.stats import binomtest

DEST=W/"reserve"
FIRST=(pd.Timestamp("2028-03-03")-pd.Timestamp("1858-11-17")).days
ID="oid parent aliases host_id ra dec"
META=ID+" trigger ebv"
VISIT="oid pid mjd band flux sigma"
TRUTH="oid parent truth branch spectroscopic"
PLAN={"start_mjd","stop_mjd","min_Ib","min_Ic","min_negatives","source","reviewer","screening_protocol"}
REVIEW={"event_first","complete_registry","blind_predictions","host_isolation","representative_negatives",
        "representative_ordinary","independent_spectra","full_followup"}

def now():
    return 40587+time.time()/86400

def require(ok,reason):
    if not ok:raise ValueError(reason)

def validate_plan(p,t):
    require(set(p)==PLAN,"Registration fields do not match protocol")
    require(all(type(p[k]) is int and p[k]>0 for k in ["start_mjd","stop_mjd","min_Ib","min_Ic","min_negatives"]),
            "Require integer dates and positive predeclared sample minima")
    require(all(isinstance(p[k],str) and p[k].strip() for k in ["source","reviewer","screening_protocol"]),
            "Require a named source, screening protocol and independent reviewer")
    require(t<p["start_mjd"]<p["stop_mjd"] and p["start_mjd"]>=FIRST,"Window is protected, retrospective or invalid")

def parse(path,fields):
    z=pd.read_csv(path,dtype=str,keep_default_na=False)
    require(len(z)>0 and set(z)==set(fields.split()),"Missing or unexpected fields in "+str(path))
    for k in z:
        require((z[k].str.strip()==z[k]).all(),"Unexpected whitespace")
        if k!="aliases":require(z[k].ne("").all(),"Missing "+k)
        if k in "ra dec trigger ebv mjd band flux sigma".split():
            z[k]=pd.to_numeric(z[k],errors="raise")
            require(np.isfinite(z[k]).all(),"Nonfinite "+k)
    return z

def norm(s):
    s=re.sub("[^a-z0-9]","",str(s).lower())
    return re.sub("^(sn|at)(?=20[0-9]{2}[a-z])","",s)

def tokens(row):
    return {norm(s) for s in [row.oid,row.parent,*re.split("[|,;]",row.aliases)] if norm(s)}

def sky(q):
    ra,dec=np.deg2rad(q.ra),np.deg2rad(q.dec)
    return np.c_[np.cos(ra)*np.cos(dec),np.sin(ra)*np.cos(dec),np.sin(dec)]

def archived():
    # Supplement a separately curated all-project exclusion file. Read identifiers only.
    tables=[]
    for path in [R/"v10/inputs/identity_records.csv.gz",R/"v101s/results/joint_parents.csv",
                 Q/"sensitivity/panel.csv",T/"screen.csv",V/"yse.csv",R/"v10_nplus/results/host_context.csv"]:
        q=pd.read_csv(path,usecols=lambda c:c in ID.split()+["object_id","galaxy","host"],
                      dtype=str,keep_default_na=False)
        q=q.rename(columns={"object_id":"oid","host":"host_id","galaxy":"host_id"})
        tables.append(q.reindex(columns=ID.split(),fill_value=""))
    z=pd.concat(tables,ignore_index=True)
    for k in ["ra","dec"]:z[k]=pd.to_numeric(z[k],errors="coerce")
    return z

def screen(m,prior,p,t):
    require(t>=p["stop_mjd"]+92,"Enrollment window and follow-up must be complete")
    require((m.trigger.ge(p["start_mjd"]) & m.trigger.lt(p["stop_mjd"])).all(),"Trigger outside registered interval")
    require(m.ebv.between(0,1).all() and m.ra.between(0,360,inclusive="left").all() and m.dec.between(-90,90).all(),"Bad coordinates or dust")
    used=set()
    for row in prior.itertuples():used.update(tokens(row))
    hosts={norm(x) for x in prior.host_id}
    hosts.update({"","0","nan","na","null","unknown","none"})
    for row in m.itertuples():
        keys=tokens(row)
        require(norm(row.oid) and norm(row.parent) and not keys&used,"Repeat identity or alias")
        require(norm(row.host_id) not in hosts,"Unresolved or shared host")
        used.update(keys)
        hosts.add(norm(row.host_id))
    xyz=sky(m)
    require(cKDTree(xyz).query(xyz,k=2)[0][:,1].min()*206265>3,"Duplicate sky position")
    pos=prior.dropna(subset=["ra","dec"])
    require(len(pos)>0 and cKDTree(sky(pos)).query(xyz)[0].min()*206265>3,"Prior sky match")

def observations(meta,vis):
    require(set(meta.oid)==set(vis.oid),"All enrolled parents need visit histories")
    require(not vis.duplicated(["oid","pid","band"]).any(),"Duplicate exposure")
    lag=vis.mjd-vis.oid.map(meta.set_index("oid").trigger)
    require(lag.between(0,90).all() and vis.band.isin([0,1]).all(),"Out of window or unsupported passband")
    require((vis.sigma.gt(0)&vis.flux.ge(3*vis.sigma)).all(),"Only quality-screened detections")
    require(lag.groupby(vis.oid).min().abs().le(1e-6).all(),"Missing trigger detection")
    return {o:g[["mjd","band","flux","sigma"]].values for o,g in vis.sort_values(["mjd","pid"]).groupby("oid")}

def dump(name,value):
    with (DEST/name).open("x",encoding="utf8") as f:json.dump(value,f,indent=2,allow_nan=False)

def bind(name,items):
    dump(name,{k:sha(DEST/k) for k in items})

def checked(name):
    for k,digest in json.loads((DEST/name).read_text()).items():
        require(sha(DEST/k)==digest,"Modified "+k)

def register(plan):
    p=json.loads(plan.read_text(encoding="utf8"))
    t=now()
    validate_plan(p,t)
    DEST.mkdir(exist_ok=False)
    dump("registration.json",dict(plan=p,record=sha(O/"record.json"),created_mjd=t))
    bind("registration_lock.json",["registration.json"])

def score_window(p,events,visits,exclusions):
    from predict7 import raw_inputs,predict
    require(not (DEST/"inputs.json").exists(),"Roster is already locked")
    source=dict(events=events,visits=visits,exclusions=exclusions)
    hashes={k:sha(v) for k,v in source.items()}
    m=parse(events,META)
    prior=pd.concat([archived(),parse(exclusions,ID)],ignore_index=True)
    screen(m,prior,p,now())
    d=observations(m,parse(visits,VISIT))
    require(hashes=={k:sha(v) for k,v in source.items()},"Source files changed while checking")
    dump("inputs.json",dict(mjd=now(),hashes=hashes,parents=len(m)))
    m=m.set_index("oid",verify_integrity=True)
    a,h=raw_inputs(m,d)
    mean,single=predict(a,h)
    out=m[["parent","trigger"]].join(mean).join(single.add_prefix("single_"))
    out["H_available"]=h.notna().all(axis=1)
    out.to_csv(DEST/"predictions.csv",mode="x",float_format="%.17g")
    dump("scored.json",dict(scored_mjd=now(),parents=len(out)))
    bind("score_lock.json",["registration_lock.json","inputs.json","predictions.csv","scored.json"])

def align_labels(pred,labels):
    truth=labels.set_index("oid",verify_integrity=True)
    require(set(truth.index)==set(pred.index),"Labels must include all and only enrolled parents")
    truth=truth.loc[pred.index]
    require(truth.parent.equals(pred.parent),"Parent mismatch")
    require(truth.truth.isin(["Ia","II","Ibc","unresolved"]).all(),"Unsupported label")
    require(truth.spectroscopic.isin(["0","1"]).all(),"Bad spectroscopic flag")
    require((~truth.branch.isin(["Ib","Ic"])|truth.truth.eq("Ibc")).all(),"Inconsistent subtype")
    return truth

def fixed_metrics(y,s,cuts):
    # Paired, class-stratified parent bootstrap via multinomial discordance counts.
    rng=np.random.default_rng(71109)
    rows=[]
    for budget in CAP:
        h=s.A.to_numpy()>cuts["A"][budget]
        for model in "ABCD":
            raw=s[model].to_numpy()>cuts[model][budget]
            floor=s.A.to_numpy()>cuts["A"]["binding" if budget=="strict" else budget]
            for policy,call in [("standalone",raw),("protected",raw|floor)]:
                r=summary(y,call,h)
                draws=rng.multinomial(y.sum(),np.array([r["gain"],r["lost"],y.sum()-r["gain"]-r["lost"]])/y.sum(),2000)
                lo,hi=np.quantile(draws[:,0]-draws[:,1],[.025,.975])
                n=r["gain"]+r["lost"]
                p=binomtest(int(r["gain"]),int(n)).pvalue if n else 1.
                rows.append(dict(model=model,budget=budget,policy=policy,**r,deltaTP_low=lo,deltaTP_high=hi,
                    paired_exact_p=p,positive_delta=r["gain"]>r["lost"],within_budget=r["FP"]<=num(sum(~y),budget),
                    FP_change=r["fp_added"]-r["fp_removed"]))
    return rows

def evaluate(p,labels,review):
    checked("score_lock.json")
    require(not (DEST/"unblind.json").exists(),"Already unblinded")
    review_data=json.loads(review.read_text(encoding="utf8"))
    require(set(review_data)==REVIEW|{"reviewer"} and review_data["reviewer"]==p["reviewer"]
            and all(type(review_data[k]) is bool for k in REVIEW),"Missing independent review fields")
    pred=pd.read_csv(DEST/"predictions.csv",dtype={"oid":str,"parent":str},keep_default_na=False,
                     float_precision="round_trip").set_index("oid",verify_integrity=True)
    dump("unblind.json",dict(label_sha256=sha(labels),review_sha256=sha(review),opened_mjd=now()))
    truth=align_labels(pred,parse(labels,TRUTH))
    checked("score_lock.json")
    lock=json.loads((DEST/"unblind.json").read_text())
    require(lock["label_sha256"]==sha(labels) and lock["review_sha256"]==sha(review),"Inputs changed")
    spec=truth.spectroscopic.eq("1")
    pos=truth.truth.eq("Ibc")
    known=truth.truth.ne("unresolved")
    counts=dict(n=len(pred),unresolved=int(sum(~known)),spectroscopic_Ibc=int(sum(pos&spec)),
                Ib=int(sum(spec&truth.branch.eq("Ib"))),Ic=int(sum(spec&truth.branch.eq("Ic"))),
                negatives=int(sum(known&~pos)))
    size=(counts["spectroscopic_Ibc"]>=100 and counts["Ib"]>=p["min_Ib"] and counts["Ic"]>=p["min_Ic"] and
          counts["negatives"]>=p["min_negatives"])
    eligible=bool(size and known.all() and spec[pos].all() and all(review_data[k] for k in REVIEW))
    items=["score_lock.json","unblind.json","assessment.json"]
    if pos.any() and counts["negatives"]:
        cuts=json.loads((O/"cuts.json").read_text())
        rows=[]
        for agg,prefix in [("mean",""),("single","single_")]:
            s=pred.loc[known,[prefix+k for k in "ABCD"]].copy()
            s.columns=list("ABCD")
            rows.extend(dict(aggregation=agg,**r) for r in fixed_metrics(pos[known].to_numpy(),s,cuts))
        pd.DataFrame(rows).to_csv(DEST/"fixed.csv",index=False,mode="x")
        items.append("fixed.csv")
    dump("assessment.json",dict(**counts,review=review_data,cohort_checks_pass=eligible,
         decision="No automatic advancement. Independent audit of gates required."))
    bind("result_lock.json",items)

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="mode",required=True)
    for name,fields in [("register",["plan"]),("score",["events","visits","exclusions"]),("evaluate",["labels","review"])]:
        cmd=sub.add_parser(name)
        for field in fields:cmd.add_argument(field,type=Path)
    args=parser.parse_args()
    require(O==W/"results","Use only the audited original")
    from verify7 import integrity
    integrity()
    if args.mode=="register":return register(args.plan)
    checked("registration_lock.json")
    reg=json.loads((DEST/"registration.json").read_text())
    require(reg["record"]==sha(O/"record.json"),"Registered model no longer matches")
    validate_plan(reg["plan"],reg["created_mjd"])
    if args.mode=="score":score_window(reg["plan"],args.events,args.visits,args.exclusions)
    else:evaluate(reg["plan"],args.labels,args.review)

if __name__=="__main__":main()
