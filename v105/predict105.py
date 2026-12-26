"""Blinded reconstruction, release seal and as-of inference. No qualification or registration."""
from math105 import *
from predict103 import intake
from confirm105 import model_file
from functools import lru_cache
import argparse
@lru_cache(maxsize=30)
def estimator(fi,pi,branch,stage):
    return joblib.load(model_file(fi,pi,branch,stage))
def classify(gr,valid,q,config):
    n=config["policy_id"]
    fi,pi,route,arch,cal,src,cut,retain=POL[n]
    params=np.array(config["parameters"])
    p=np.full((len(gr),3),np.nan)
    d=np.full(len(gr),-1,int)
    entropy=np.full(len(gr),np.nan)
    reason=np.full(len(gr),"insufficient visits",object)
    path=np.full(len(gr),"none",object)
    for b in (0,1):
        j=valid&(q==b)
        if not j.any():continue
        branch=b if route and not (pi==0 and b==0) else -1
        path[j]=["sparse","well","pooled"][branch]
        raw=[]
        for stage in STAGES:
            prob=estimator(fi,pi,branch,stage).predict_proba(gr[j])
            raw.append(prob if stage=="flat" else prob[:,1:])
        pred=predict(np.ascontiguousarray(np.column_stack(raw)),arch,cal,params[:2])
        calls=decide(pred,q[j],arch,params[2:4],retain)
        entropy[j]=-(pred*np.log(pred.clip(1.e-12))).sum(1)/np.log(3)
        pred[calls<0]=np.nan
        p[j]=pred;d[j]=calls
        reason[j]=np.where(calls<0,"uncertainty abstention","no qualifying cutoff" if params[2+b]>1 else "fixed rule")
    return p,d,reason,path,entropy
def replay():
    h,x,y,tr,te,f,s=layout()
    cfg=json.loads((DEV/"parameters.json").read_text())
    ob=pd.read_csv(B.V/"inputs/replay_hosts.csv",index_col=0,float_precision="round_trip")
    obs=pd.read_csv(B.V/"inputs/replay_detections.csv.gz",float_precision="round_trip")
    det=obs.assign(available_mjd=obs.mjd)
    objects=ob[["parent","MWEBV"]].assign(asof_mjd=obs.mjd.max()+1.)
    raw= intake(objects,det)
    expired=intake(objects,det.assign(available_mjd=obs.mjd.max()+10))
    assert not expired[1].any() and np.isnan(raw[0]["z"]).all()
    assert np.array_equal(raw[2],h.loc[objects.index].Q_D)
    try:intake(objects.assign(truth="Ia"),det)
    except ValueError:pass
    else:raise AssertionError("Labels accepted")
    rows=[];logs=[]
    with np.load(DEV/"forecasts.npz",allow_pickle=False) as a:
        keys=list(a["keys"]);p=a["p"];d=a["d"]
        assert np.array_equal(a["ids"],h.index[te]) and list(cfg)==keys
        loc=pd.Index(a["ids"]).get_indexer(objects.index)
        assert min(loc)>=0
    for k,name in enumerate(keys):
        for label,gr,valid,q,ix in [("raw",raw[0]["gr"],raw[1],raw[2],loc),
                ("checkpoint",x["gr"][te],h.ok_gr.values[te],h.Q_D.values[te],np.arange(len(te)))]:
            pp,dd,reason,path,unc=classify(gr,valid,q,cfg[name])
            err=np.nanmax(abs(pp-p[k,ix]))
            ok=np.isclose(pp,p[k,ix],atol=2.e-6,rtol=0,equal_nan=True).all(1)&(dd==d[k,ix])
            assert ok.all(),(name,label,err)
            rows.append(dict(key=name,source=label,n=len(ix),passed=sum(ok),max_error=err))
            if label=="checkpoint":
                reason[~valid&h.ok_force.values[te]]="forced only"
                logs.append(pd.DataFrame(dict(object_id=h.index[te],key=name,branch=path,reason=reason,entropy=unc,decision=dd)))
    df=pd.DataFrame(rows)
    df.to_csv(DEV/"replay.csv",index=False)
    pd.concat(logs).to_csv(DEV/"decisions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(df.groupby("source").agg({"n":"sum","passed":"sum","max_error":"max"}).to_string(),flush=True)
def seal():
    locked(R/"plan.json")
    sources=[HERE/f for f in ["predict105.py","math105.py","select105.py","confirm105.py","nested105.py","validate105.py"]]
    sources+=[R/"plan.json",PRE/"reproduction.json",*CACHE.glob("*.npz"),*F.glob("*.npz"),*DEV.glob("*")]
    assert len(list(CACHE.glob("*.npz")))==161 and len(list(F.glob("*.npz")))==161
    lock(R/"seal.json",sources)
    print("Historical decision and forecasts locked",locked(R/"seal.json"),flush=True)
if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--replay",action="store_true")
    arg.add_argument("--seal",action="store_true")
    arg.add_argument("--policy-id",type=int)
    for k in ("objects","detections","out"):arg.add_argument("--"+k,type=Path)
    a=arg.parse_args()
    if a.replay:
        if (R/"seal.json").exists():locked(R/"seal.json")
        replay()
        if a.seal:seal()
    else:
        if not (a.objects and a.detections and a.out):arg.error("Supply --objects, --detections and --out")
        locked(R/"plan.json");locked(R/"seal.json")
        ob=pd.read_csv(a.objects,index_col="object_id",float_precision="round_trip")
        if set(ob.columns)!={"parent","MWEBV","asof_mjd"}:raise ValueError("Only parent, MWEBV and asof_mjd after object_id")
        det=pd.read_csv(a.detections,float_precision="round_trip")
        data,valid,q,z=intake(ob,det)
        name=json.loads((DEV/"selection.json").read_text())["diagnostic"]
        if a.policy_id is not None:
            if not 0<=a.policy_id<len(POL):arg.error("Unknown ID")
            name=code(a.policy_id)
        params=json.loads((DEV/"parameters.json").read_text())
        if name not in params:arg.error("Only saved research policies are available")
        p,d,reason,path,entropy=classify(data["gr"],valid,q,params[name])
        out=ob[["parent"]].copy()
        out[B.CL]=p
        out["decision"]=np.array(B.CL+["abstain"])[d]
        out["entropy"]=entropy
        out["branch"]=path;out["reason"]=reason
        out["research_policy"]=name
        out.to_csv(a.out,mode="x")
