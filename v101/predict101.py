"""Research inference with no dependency on evaluation labels or future measurements."""
from base import *
import argparse

def load_model(key):
    if key not in ("lgb__dated__gr+z","extra__dated__gr+z","lgb__original__gr+z","extra__original__gr+z"):
        raise ValueError("Only original or dated research probes are available here")
    f=R/"models"/(key+".joblib")
    if sha(f)!=json.loads((R/"seal.json").read_text())[f.relative_to(HERE).as_posix()]:
        raise ValueError("Checkpoint no longer matches seal")
    return joblib.load(f)

def raw(objects,obs,key):
    if objects.empty or objects.index.hasnans or not objects.index.is_unique or not objects.parent.is_unique or objects.parent.isna().any():
        raise ValueError("Need unique physical IDs")
    if set(objects.columns)-{"parent","redshift","MWEBV","ra","dec"}:raise ValueError("Unexpected metadata")
    if set(obs.columns)!={"object_id","mjd","band","flux","error"} or not set(obs.object_id)<=set(objects.index):
        raise ValueError("Unexpected detections")
    cp=load_model(key)
    arr=[]
    valid=[]
    for oid,row in objects.iterrows():
        if not np.isfinite(row.MWEBV) or row.MWEBV<0:raise ValueError("Invalid extinction")
        part=obs[obs.object_id.eq(oid)]
        d=np.column_stack((part.mjd,part.band.map({"g":0,"r":1}),part.flux,part.error)).astype(float)
        if not np.isfinite(d).all() or np.any(d[:,3]<=0):raise ValueError("Bad band, flux or error")
        d,_=clip(np.unique(d,axis=0))
        v=usable(d)
        valid.append(v)
        z=row.get("redshift",np.nan)
        phys=np.r_[draws(d,z,row.MWEBV,n=1)[0],z] if z>0 and np.isfinite(z) else np.full(61,np.nan)
        arr.append(np.r_[summarize(d,row.MWEBV),phys])
    p=np.full((len(arr),3),np.nan)
    if any(valid):
        p[valid]=calibrated(cp["estimator"].predict_proba(np.array(arr,dtype="f4")[valid]),cp["temp"])
    out=objects[["parent"]].copy()
    out[CL]=p
    out["decision"]=np.array(CL+["abstain"])[decisions(p,cp["cut"])]
    return out

def replay():
    obj=pd.read_csv(V/"inputs/replay_hosts.csv",index_col=0,float_precision="round_trip")
    obs=pd.read_csv(V/"inputs/replay_detections.csv.gz",float_precision="round_trip")
    ref=pd.read_csv(R/"forecast.csv.gz",index_col="object_id",float_precision="round_trip")
    rows=[]
    for family in ["lgb","extra"]:
        for arm in ["original","dated"]:
            key=family+"__"+arm+"__gr+z"
            q=raw(obj,obs,key)
            b=ref[ref.key==key].loc[q.index]
            ok=np.isclose(q[CL],b[CL],atol=2e-6,rtol=0,equal_nan=True).all(axis=1)
            dec=np.array_equal(np.array(CL+["abstain"])[b.decision],q.decision)
            diff=np.nanmax(np.abs(q[CL].values-b[CL].values))
            print(key,"raw",sum(ok),"/",len(b),"decision",dec,"max abs",diff,flush=True)
            rows.append(dict(key=key,passed=sum(ok),n=len(b),decisions=dec,max_abs=diff))
            assert ok.all() and dec
    obj=obj.iloc[:1]
    assert raw(obj,obs.iloc[:0],key).decision.item()=="abstain"
    try:raw(obj.assign(truth="Ia"),obs.iloc[:0],key)
    except ValueError:pass
    else:raise AssertionError("Accepted outcome column")
    pd.DataFrame(rows).to_csv(R/"replay.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--replay",action="store_true")
    p.add_argument("--learner",choices=["lgb","extra"],default="lgb")
    p.add_argument("--pool",choices=["original","dated"],default="dated")
    for field in ("objects","detections","out"):p.add_argument("--"+field,type=Path)
    args=p.parse_args()
    if args.replay:replay()
    else:
        if not(args.objects and args.detections and args.out):p.error("Supply --objects --detections --out")
        objects=pd.read_csv(args.objects,index_col="object_id",float_precision="round_trip")
        obs=pd.read_csv(args.detections,float_precision="round_trip")
        raw(objects,obs,args.learner+"__"+args.pool+"__gr+z").to_csv(args.out,mode="x")
