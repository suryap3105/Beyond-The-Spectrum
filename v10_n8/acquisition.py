"""Create-only prospective acquisition. No queries for live or protected outcomes."""
from common8 import *
import re,time,uuid,argparse
from reserve7 import FIRST,norm,tokens,sky,archived,parse,observations,ID,VISIT
from scipy.spatial import cKDTree
from endpoints import evaluate,subtypes

STORE=W/"prospective"
GROUPS=["development","calibration","qualification"]
MINIMA={"Ib":30,"Ic":30,"Ic_BL":15,"Ibn":10,"Ibc_unspecified":15}
NEG={"normal":"Ia","91bg":"Ia","peculiar_Ia":"Ia","normal_II":"II","IIb":"II","IIn":"II","other_CC":"other_CC"}
EVENT=ID+" trigger ebv survey discovery_date source_event_id unclassified"
LABEL="oid parent truth subtype classification_date spectroscopic_status spectroscopic_source classification_source classification_confidence label_review_status redshift"
REVIEW=["independent_spectra","host_isolation","representative_ordinary","representative_negatives",
        "complete_event_first_frame","no_prior_classifications","complete_90d","blind_predictions","observation_provenance"]
FIELDS=("parent_id oid survey source_event_id aliases cohort discovery_date trigger_date registered_date classification_date redshift "
        "host_identifier spectroscopic_status spectroscopic_source classification_source subtype classification_confidence "
        "observation_start observation_end g_measurement_count r_measurement_count i_measurement_count followup_complete_90d "
        "label_review_status qualification_eligibility truth").split()
def now():return 40587+time.time()/86400
def iso(t):return (pd.Timestamp("1858-11-17",tz="UTC")+pd.Timedelta(days=float(t))).isoformat()
def mjd(v):return pd.to_datetime(v,utc=True,format="mixed").astype("datetime64[ns, UTC]").astype("int64")/8.64e13+40587
def blueprint():
    return dict(status="design_locked_enrollment_closed",groups=GROUPS,earliest_start_mjd=FIRST,earliest_start_utc="2028-03-03",
        windows=None,min_spectroscopic_Ibc=100,branch_minimum=MINIMA,negative_strata=NEG,
        minimum_negatives=2200,minimum_calibration_negatives=295,followup_days=90,review_lag_days=2,
        analysis=["exact_original","independent_five_rotation"],primary="five_rotation_mean",sensitivity="preassigned_single",
        primary_comparison="B vs H at fixed binding",prior=.083,minimum_precision=.70,maximum_H_losses=0,
        arms=MODELS,thresholds=cuts(),baseline_sha256=(W/"baseline.sha256").read_text().strip(),
        source="Complete quality-screened ZTF g/r discovery stream, additional i for tracking only",
        independent_review=REVIEW,gate="positive deltaTP and paired lower limit, exact p<0.05, budget and no subtype regression, external review",
        event_count=0,blind_opened=False)
def dashboard(folder,ledger):
    csv(folder/"event_registry.csv",ledger[FIELDS])
    cov=[];follow=[]
    for group in GROUPS:
        q=ledger[ledger.cohort.eq(group)]
        ok=q.followup_complete_90d.eq(True)&q.label_review_status.eq("verified")&q.spectroscopic_status.eq("confirmed")
        for tag,minimum in (MINIMA|{k:1 for k in NEG}).items():
            seen=int(sum(ok&q.subtype.eq(tag)))
            target=minimum if group=="qualification" else None
            cov.append(dict(cohort=group,subtype=tag,verified_mature=seen,minimum=target,
                            shortfall=max(0,target-seen) if target else None))
        follow.append(dict(cohort=group,enrolled=len(q),mature=sum(q.followup_complete_90d.eq(True)),
            incomplete=sum(~q.followup_complete_90d.eq(True)),unresolved=sum(~ok),reviewed=sum(ok),
            mature_spectroscopic_Ibc=sum(ok&q.truth.eq("Ibc")),confirmed_negative=sum(ok&q.truth.isin(["Ia","II","other_CC"]))))
    csv(folder/"subtype_coverage_dashboard.csv",cov)
    csv(folder/"followup_completeness.csv",follow)
def prepare():
    dashboard(OUT,pd.DataFrame(columns=FIELDS))
    dump(OUT/"qualification_reserve_manifest.json",blueprint())
    for name,fields in [("events",EVENT),("visits",VISIT),("exclusions",ID),("labels",LABEL)]:
        csv(OUT/"templates"/(name+".csv"),pd.DataFrame(columns=fields.split()))
    csv(OUT/"templates/coverage.csv",pd.DataFrame(columns=["oid","through_mjd","source_receipt"]))
    dump(OUT/"templates/review.json",dict.fromkeys(REVIEW,False)|dict(reviewer="",attestation_id="",prediction_sha256=""))
    dump(OUT/"templates/windows.json",dict(windows={g:[None,None] for g in GROUPS},reviewer="",registration_id="",source_policy_id=""))
    dump(OUT/"protocol_lock.json",digests([W/"design.md",W/"event_acquisition_protocol.md",W/"acquisition.py",W/"endpoints.py",
            W/"common8.py",W/"inference.py",W/"baseline.sha256",OUT/"qualification_reserve_manifest.json"]))
def validate_plan(plan,t):
    insist(set(plan)=={"windows","reviewer","registration_id","source_policy_id"},"Unexpected plan fields")
    insist(all(isinstance(plan[k],str) and plan[k].strip() for k in plan if k!="windows"),"Registration details required")
    windows=plan["windows"]
    insist(set(windows)==set(GROUPS),"Need three disjoint groups")
    last=FIRST
    for g in GROUPS:
        lo,hi=windows[g]
        insist(type(lo)==type(hi)==int and t<lo<hi and lo>=last,"Protected, overlapping or retrospective window")
        last=hi+(92 if g=="calibration" else 0)

def prior_keys():
    # Additional archives absent from the old N7 exclusion screen.
    frames=[archived()]
    for path in [Y/"validation_parents.csv",A/"des_registry.csv"]:
        d=pd.read_csv(path,dtype=str,keep_default_na=False,usecols=lambda c:c in ["oid","alias","ra","dec"])
        d=d.rename(columns={"alias":"aliases"}).reindex(columns=ID.split(),fill_value="")
        for k in ["ra","dec"]:d[k]=pd.to_numeric(d[k],errors="coerce")
        frames.append(d)
    return pd.concat(frames,ignore_index=True)

def identity(m,prior):
    insist(m.ra.between(0,360,inclusive="left").all() and m.dec.between(-90,90).all() and m.ebv.between(0,1).all(),"Coordinates or dust")
    existing=set()
    for row in prior.itertuples():existing.update(tokens(row))
    hosts={norm(h) for h in prior.host_id}|{"","unknown","nan","na","none","null","0","unresolved"}
    for row in m.itertuples():
        names=tokens(row)
        insist(norm(row.oid) and norm(row.parent) and not names&existing,"Reused identity")
        insist(norm(row.host_id) not in hosts,"Missing or reused host")
        existing.update(names);hosts.add(norm(row.host_id))
    xyz=sky(m[["ra","dec"]].astype(float))
    old=prior.dropna(subset=["ra","dec"])
    insist(len(old)>0 and cKDTree(sky(old[["ra","dec"]].astype(float))).query(xyz)[0].min()*206265>3,"Prior sky overlap")
    insist(cKDTree(xyz).query(xyz,k=2)[0][:,1].min()*206265>3,"Peer sky overlap")

def seal(folder):
    dump(folder/"lock.json",digests([p for p in folder.iterdir() if p.is_file()],folder))
def check(folder):
    refs=load(folder/"lock.json")
    insist(set(refs)=={p.name for p in folder.iterdir() if p.name!="lock.json"},"Inventory changed")
    verify(refs,folder)
def register(plan,exclusions):
    insist(not STORE.exists(),"Already registered")
    p=load(plan)
    validate_plan(p,now())
    ex=parse(exclusions,ID)
    insist(ex.ra.between(0,360,inclusive="left").all() and ex.dec.between(-90,90).all(),"Invalid prior coordinates")
    folder=STORE/"registration"
    dump(folder/"registration.json",dict(registered=now(),plan=p,protocol=sha(OUT/"protocol_lock.json")))
    csv(folder/"exclusions.csv",ex)
    seal(folder)
def frame(group):
    folder=STORE/"registration"
    check(folder)
    obj=load(folder/"registration.json")
    insist(obj["protocol"]==sha(OUT/"protocol_lock.json"),"Protocol change")
    validate_plan(obj["plan"],obj["registered"])
    return obj["plan"]["windows"][group]
def batches(group):
    blocks=[]
    for f in sorted((STORE/group/"enroll").glob("*")):
        check(f)
        d=parse(f/"events.csv",EVENT)
        d["registered"]=load(f/"receipt.json")["mjd"]
        d["cohort"]=group
        blocks.append(d)
    return pd.concat(blocks,ignore_index=True) if blocks else pd.DataFrame(columns=EVENT.split()+["registered","cohort"])
def roster():
    blocks=[batches(g) for g in GROUPS]
    return pd.concat([d for d in blocks if len(d)],ignore_index=True) if sum(map(len,blocks)) else blocks[0]
def prior():
    return pd.concat([prior_keys(),parse(STORE/"registration/exclusions.csv",ID)],ignore_index=True)
def enroll(group,events):
    lo,hi=frame(group)
    t=now()
    insist(lo<=t<hi and not (STORE/group/"predictions").exists(),"Enrollment closed")
    if group=="qualification":
        check(STORE/"calibration"/"outcome")
        insist((STORE/"calibration/outcome/thresholds.json").is_file(),"No eligible calibration cohort")
    m=parse(events,EVENT)
    insist(m.unclassified.eq("1").all() and m.survey.eq("ZTF").all(),"Require unclassified ZTF stream")
    insist(m.trigger.between(lo,t).all() and mjd(m.discovery_date).between(FIRST,t).all(),"Protected or future date")
    before=roster()
    combined=pd.concat([before[m.columns],m],ignore_index=True) if len(before) else m
    insist(combined.source_event_id.is_unique,"Duplicate source ID")
    identity(combined,prior())
    folder=STORE/group/"enroll"/uuid.uuid4().hex
    csv(folder/"events.csv",m)
    dump(folder/"receipt.json",dict(mjd=t,source_hash=sha(events),parents=len(m)))
    csv(folder/"event_registry.csv",registry(m.assign(registered=t,cohort=group)))
    seal(folder)
def registry(m,vis=None,mature=False):
    out=m.rename(columns={"parent":"parent_id","host_id":"host_identifier"}).reindex(columns=FIELDS)
    out["registered_date"]=m.registered.map(iso)
    out["trigger_date"]=m.trigger.map(iso)
    out["followup_complete_90d"]=mature
    out["qualification_eligibility"]="pending" if m.cohort.eq("qualification").all() else "excluded"
    out["label_review_status"]="sealed"
    if vis is not None:
        for k,b in enumerate("gri"):
            out[b+"_measurement_count"]=m.oid.map(vis[vis.band.eq(k)].groupby("oid").size()).fillna(0).astype(int)
        days=vis.groupby("oid").mjd
        out["observation_start"]=m.oid.map(days.min()).map(iso)
        out["observation_end"]=m.oid.map(days.max()).map(iso)
    return out
def visit_inputs(m,vis,t):
    insist(not vis.duplicated(["oid","pid","band"]).any() and vis.band.isin([0,1,2]).all(),"Bad exposure")
    lag=vis.mjd-vis.oid.map(m.set_index("oid").trigger)
    insist(lag.between(0,90).all() and vis.mjd.le(t).all(),"Outside registered visit horizon")
    insist(vis.sigma.gt(0).all() and vis.flux.ge(3*vis.sigma).all(),"Require detections")
    return observations(m,vis.loc[vis.band.ne(2)])
def score(group,visits,coverage,tracking=False):
    lo,hi=frame(group)
    t=now()
    folder=STORE/group/"predictions"
    insist(not folder.exists(),"Predictions locked")
    m=batches(group)
    insist(len(m)>0,"No enrollment")
    identity(roster(),prior())
    vis=parse(visits,VISIT)
    curves=visit_inputs(m,vis,t)
    cov=parse(coverage,"oid through_mjd source_receipt")
    end=pd.to_numeric(cov.set_index("oid",verify_integrity=True).through_mjd,errors="raise")
    insist(set(end.index)==set(m.oid) and end.le(t).all() and end.ge(vis.groupby("oid").mjd.max().reindex(end.index)).all(),"Incomplete receipt")
    mature=m.oid.map(end).ge(m.trigger+90)&(m.trigger+92<=t)
    ledger=registry(m,vis,mature)
    if tracking:
        snapshot=STORE/group/"tracking"/uuid.uuid4().hex
        dashboard(snapshot,ledger)
        csv(snapshot/"coverage.csv",cov)
        csv(snapshot/"visits.csv",vis)
        seal(snapshot)
        return
    insist(t>=hi+92 and mature.all(),"Coverage or reporting lag insufficient")
    current=vis.set_index(["oid","pid","band"],verify_integrity=True).sort_index()
    for snapshot in (STORE/group/"tracking").glob("*"):
        check(snapshot)
        past=parse(snapshot/"visits.csv",VISIT).set_index(["oid","pid","band"],verify_integrity=True)
        insist(past.index.isin(current.index).all(),"Tracked detection omitted")
        np.testing.assert_allclose(current.loc[past.index].values,past.values,rtol=1e-12,atol=1e-10)
    limits={"exact_original":cuts()}
    if group=="qualification":
        check(STORE/"calibration"/"outcome")
        limits["independent_five_rotation"]=load(STORE/"calibration/outcome/thresholds.json")
    from inference import predict
    z,one=predict(m.set_index("oid"),curves)
    insist(z.index.equals(one.index) and np.isfinite(z).all().all() and np.isfinite(one).all().all(),"Prediction error")
    ledger=ledger.set_index("oid").loc[z.index]
    csv(folder/"ledger.csv",ledger.reset_index())
    csv(folder/"visits.csv",vis)
    csv(folder/"coverage.csv",cov)
    csv(folder/"predictions.csv",z.join(one.add_prefix("single_")).reset_index())
    dump(folder/"thresholds.json",limits)
    dump(folder/"metadata.json",dict(time=t,protocol=sha(OUT/"protocol_lock.json"),
        roster=digests((STORE/group/"enroll").glob("*/lock.json"),STORE),registration=sha(STORE/"registration/lock.json"),
        calibration=sha(STORE/"calibration/outcome/lock.json") if group=="qualification" else None))
    seal(folder)

def validate_labels(ledger,labels):
    z=labels.set_index("oid",verify_integrity=True)
    insist(set(z.index)==set(ledger.index),"Require all parents, including unresolved")
    z=z.loc[ledger.index]
    insist(z.parent.equals(ledger.parent_id),"Parent mismatch")
    resolved=z.truth.ne("unresolved")
    mapping={k:"Ibc" for k in MINIMA}|NEG|{"unresolved":"unresolved"}
    insist(z.subtype.map(mapping).eq(z.truth).all(),"Inconsistent taxonomy")
    t=mjd(z.loc[resolved,"classification_date"])
    insist((t>mjd(ledger.loc[resolved,"registered_date"])).all() and t.le(now()).all(),"Classification precedes enrollment or is in the future")
    insist(pd.to_numeric(z.loc[resolved,"classification_confidence"]).between(0,1).all(),"Confidence must be a probability")
    for key in ("classification_source","spectroscopic_source"):
        insist(~z.loc[resolved,key].str.lower().isin(["unknown","na","none","-"]).any(),"Missing source")
    ok=resolved&z.spectroscopic_status.eq("confirmed")&z.label_review_status.eq("verified")
    insist((ok==resolved).all(),"Unverified outcomes must remain unresolved")
    return z,ok

def evaluate_locked(group,labels,review):
    frame(group)
    f=STORE/group/"predictions"
    check(f)
    meta=load(f/"metadata.json")
    insist(meta["protocol"]==sha(OUT/"protocol_lock.json") and meta["registration"]==sha(STORE/"registration/lock.json"),"Changed registration")
    insist(meta["roster"]==digests((STORE/group/"enroll").glob("*/lock.json"),STORE),"Changed membership")
    identity(roster(),prior())
    if group=="qualification":
        check(STORE/"calibration/outcome")
        insist(meta["calibration"]==sha(STORE/"calibration/outcome/lock.json"),"Changed calibration")
    reviewer=load(review)
    plan=load(STORE/"registration/registration.json")["plan"]
    insist(set(reviewer)==set(REVIEW)|{"reviewer","attestation_id","prediction_sha256"} and
           reviewer["reviewer"]==plan["reviewer"] and reviewer["attestation_id"].strip() and
           reviewer["prediction_sha256"]==sha(f/"lock.json") and all(type(reviewer[k]) is bool for k in REVIEW),"Review or external digest missing")
    out=STORE/group/"outcome"
    # Exclusive creation consumes the single opening before reading any labels.
    out.mkdir(exist_ok=False)
    h=sha(labels)
    dump(out/"opening.json",dict(opened=now(),digest=h,review=reviewer))
    ledger=pd.read_csv(f/"ledger.csv",dtype=str,keep_default_na=False).set_index("oid",verify_integrity=True)
    z,ok=validate_labels(ledger,parse(labels,LABEL))
    insist(sha(labels)==h,"Label file changed")
    csv(out/"labels.csv",z.reset_index())
    check(f)
    for col in z.columns.intersection(ledger.columns):ledger[col]=z[col]
    all_reviewed=all(reviewer[k] for k in REVIEW) and bool(ok.all())
    positive=z.truth.eq("Ibc")
    size=all((z.subtype==k).sum()>=v for k,v in MINIMA.items()) and positive.sum()>=100
    negative=ok&~positive
    adequate=bool(size and negative.sum()>=2200 and set(NEG)<=set(z.subtype))
    eligible=group=="qualification" and all_reviewed and adequate
    ledger["qualification_eligibility"]="cohort_review_pending" if eligible else "excluded"
    dashboard(out,ledger.reset_index())
    s=pd.read_csv(f/"predictions.csv",dtype={"oid":str},keep_default_na=False,float_precision="round_trip").set_index("oid",verify_integrity=True).loc[z.index]
    q=z.rename(columns={"subtype":"branch"}).loc[ok]
    if group=="calibration" and all_reviewed and sum(negative)>=295 and positive.any() and now()<frame("qualification")[0]:
        independent={m:{b:float(threshold(s.loc[negative,m].values,b)) for b in CAP} for m in "ABCD"}
        dump(out/"thresholds.json",independent)
    results=[];sub=[];transitions=[];checks=[]
    if q.truth.eq("Ibc").any() and q.truth.ne("Ibc").any():
        for analysis,limits in load(f/"thresholds.json").items():
            for how,prefix in [("five",""),("single","single_")]:
                # The new calibration is valid only at its declared aggregation.
                if analysis!="exact_original" and prefix:continue
                a=s.loc[q.index,[prefix+m for m in "ABCD"]].copy()
                a.columns=list("ABCD")
                tag=dict(protocol=analysis,aggregation=how,cohort=group)
                metrics,tr,_=evaluate(q,a,limits,tag)
                results.append(metrics);transitions.append(tr)
                st=pd.DataFrame(subtypes(q,a,limits,tag))
                sub.append(st)
                bind=metrics.query("budget=='binding'").set_index("model")
                b=bind.loc["B"]
                delta=st[st.model.eq("B")].set_index("subtype").deltaTP
                count_gate=bool(b.deltaTP>0 and b.lost==0 and b.within_cap and b.PPV083>=.70)
                evidence=bool(b.deltaTP_low>0 and b.deltaTP_p<.05 and b.pAUC>bind.at["A","pAUC"])
                stable=bool(delta.reindex(BRANCHES).ge(0).all())
                checks.append(dict(**tag,cohort_eligible=eligible,count_gate=count_gate,evidence=evidence,
                    subtype_nonregression=stable,ready_for_external_audit=eligible and not prefix and count_gate and evidence and stable))
        csv(out/"fixed_operating.csv",pd.concat(results))
        csv(out/"subtypes.csv",pd.concat(sub))
        csv(out/"transitions.csv.gz",pd.concat(transitions))
        csv(out/"decision_review.csv",checks)
    dump(out/"assessment.json",dict(eligible_for_review=eligible,confirmed=int(ok.sum()),unresolved=int((~ok).sum()),
           verified_Ibc=int((positive&ok).sum()),auto_promote=False,independent_replication_required=True))
    seal(out)

def main():
    p=argparse.ArgumentParser()
    cmd=p.add_subparsers(dest="mode",required=True)
    for mode,args in dict(register=["plan","exclusions"],enroll=["events"],track=["visits","coverage"],
                          score=["visits","coverage"],evaluate=["labels","review"]).items():
        a=cmd.add_parser(mode)
        if mode!="register":a.add_argument("group",choices=GROUPS)
        for k in args:a.add_argument(k,type=Path)
    a=p.parse_args()
    insist(OUT==W/"results","Official record only")
    baseline_check(full=True)
    verify(load(OUT/"protocol_lock.json"))
    insist(sha(OUT/"protocol_lock.json")==load(OUT/"record.json")["files"]["protocol_lock.json"],"Protocol not sealed")
    insist(sha(OUT/"record.json")==(W/"record.sha256").read_text().strip(),"Study record changed")
    if a.mode=="register":register(a.plan,a.exclusions)
    elif a.mode=="enroll":enroll(a.group,a.events)
    elif a.mode in ["track","score"]:score(a.group,a.visits,a.coverage,a.mode=="track")
    else:evaluate_locked(a.group,a.labels,a.review)
if __name__=="__main__":main()
