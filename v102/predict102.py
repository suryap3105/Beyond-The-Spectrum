"""Offline research replay. No evaluation outcomes required for inference."""
from common102 import *
from physical import physical, SCHEMA
import argparse, warnings
warnings.filterwarnings("ignore",message="X does not have valid feature names")

def extract(ds,z,ebv,host):
    first=np.asarray([B.summarize(d,e) for d,e in zip(ds,ebv)],dtype="f4")
    second=np.asarray([np.r_[B.draws(d,r,e,n=1)[0],r] if np.isfinite(r) and r>0 else np.full(61,np.nan)
                     for d,r,e in zip(ds,z,ebv)],dtype="f4")
    return dict(gr=first,z=second,**physical(ds,z,ebv,host,second))
def predict(m,x,valid):
    p=np.full((len(valid),3),np.nan)
    if np.any(valid):
        a=matrix(x,m["cols"])[valid]
        p[valid]=B.calibrated(m["estimator"].predict_proba(a),m["temp"])
    return p,B.decisions(p,m["cut"])
def load(key):
    if key not in {a+"__"+b for a in D["families"] for b in ["base","full"]}:raise ValueError("Unknown checkpoint")
    src=MODEL/(key+".joblib")
    if (R/"seal.json").exists():
        signatures=json.loads((R/"seal.json").read_text())["sha256"]
        for f in [src,HERE/"physical.py",HERE/"common102.py",HERE/"design.json",HERE/"predict102.py"]:
            if B.sha(f)!=signatures[f.relative_to(HERE.parent).as_posix()]:raise ValueError("Changed "+f.name)
    return joblib.load(src)

def raw(objects,obs,host=None):
    if objects.empty or not {"parent","MWEBV"}<=set(objects.columns) or set(objects.columns)-{"parent","MWEBV","redshift","ra","dec"}:
        raise ValueError("Unexpected metadata")
    if objects.index.hasnans or not objects.index.is_unique or not objects.parent.is_unique or objects.parent.isna().any():
        raise ValueError("Need distinct parents")
    if set(obs.columns)!={"object_id","band","mjd","flux","error"} or not set(obs.object_id)<=set(objects.index):
        raise ValueError("Unexpected detections")
    if host is None:host=pd.DataFrame(np.nan,index=objects.index,columns=HOST)
    if set(host.columns)!=set(HOST) or not host.index.is_unique or not set(host.index)<=set(objects.index):
        raise ValueError("Supply accepted host fields only")
    host=host.reindex(objects.index)[HOST].astype(float)
    if np.isinf(host.to_numpy()).any() or (host[HOST[3:]]<0).any().any():raise ValueError("Bad host values")
    host=host.where(host[["g_r","r_i"]].notna().all(axis=1),axis=0)
    e=objects.MWEBV.to_numpy(float)
    z=objects.reindex(columns=["redshift"]).redshift.to_numpy(float)
    if not np.isfinite(e).all() or (e<0).any() or np.isinf(z).any():raise ValueError("Invalid metadata")
    ds=[]
    for oid in objects.index:
        b=obs[obs.object_id.eq(oid)]
        a=np.column_stack([b.mjd,b.band.map({"g":0,"r":1}),b.flux,b.error]).astype(float)
        if not np.isfinite(a).all() or (a[:,3]<=0).any():raise ValueError("Bad detection")
        ds.append(B.clip(np.unique(a,axis=0))[0])
    return extract(ds,z,e,host),np.array([B.usable(d) for d in ds])

def replay():
    obj=pd.read_csv(B.V/"inputs/replay_hosts.csv",index_col=0,float_precision="round_trip")
    obs=pd.read_csv(B.V/"inputs/replay_detections.csv.gz",float_precision="round_trip")
    x,valid=raw(obj,obs,context(obj.index))
    out=[]
    with np.load(R/"predictions.npz",allow_pickle=False) as saved:
        ix=pd.Index(saved["later"]).get_indexer(obj.index)
        assert (ix>=0).all()
        for fam in D["families"]:
            for arm in ("base","full"):
                key=fam+"__"+arm
                p,d=predict(load(key),x,valid)
                r=saved[key+"__prob"][ix]
                ok=np.isclose(p,r,atol=2.e-6,rtol=0,equal_nan=True).all(axis=1)
                same=d==saved[key+"__decision"][ix]
                print("raw",key,sum(ok),sum(same),np.nanmax(abs(p-r)),flush=True)
                out.append(dict(key=key,n=len(ok),passed=sum(ok),decisions=sum(same),max_diff=np.nanmax(abs(p-r))))
                assert ok.all() and same.all()
    obj=obj.iloc[:1]
    blank,s=raw(obj,obs.iloc[:0])
    assert predict(load("extra__full"),blank,s)[1][0]==-1
    for args in [(obj.assign(truth="Ibc"),obs.iloc[:0]),(obj,obs.iloc[:0].assign(subtype="Ib")),
                 (obj,pd.DataFrame([[obj.index[0],60001,"g",1,0]],columns=["object_id","mjd","band","flux","error"]))]:
        try:raw(*args)
        except ValueError:pass
        else:raise AssertionError("Invalid input accepted")
    pd.DataFrame(out).to_csv(R/"replay.csv",index=False)

def stress():
    h,x,y,te=data()
    ids=h.index[te]
    v=curves(h)
    ds=[v[i][0] for i in ids]
    z=h.redshift.to_numpy(float)[te]
    e=h.MWEBV.to_numpy(float)[te]
    host=context(ids)
    valid=h.ok_gr.values[te]
    models={k:load(k+"__full") for k in D["families"]}
    out={"ids":ids.to_numpy(str)}
    frozen={k:b[te] for k,b in x.items()}
    for test in ["no_host","no_z","z_plus","z_minus","dust03","dust06"]:
        if test=="no_host":
            a=dict(frozen,context=np.full_like(frozen["context"],np.nan))
        elif test=="no_z":
            a=dict(frozen)
            for k in ["z"]+[k for k in BLOCKS if k!="context"]:a[k]=np.full_like(a[k],np.nan)
            a["context"]=a["context"].copy()
            a["context"][:,[4,8]]=np.nan
        else:
            znew=z.copy()
            dust=0.
            if test.startswith("z_"):
                znew[z>0]+= .001 if test=="z_plus" else -.001
            else:
                dust=(.3 if test=="dust03" else .6)/3.1
            # Applying a negative correction injects dimming at fixed noise and cadence.
            # Host galaxy is unaffected by the hypothetical additional SN sight-line dust.
            a=extract(ds,znew,e-dust,host)
            if dust:a["context"]=frozen["context"]
        for fam,m in models.items():
            p,d=predict(m,a,valid)
            out[fam+"__"+test+"__prob"]=p
            out[fam+"__"+test+"__decision"]=d
        print(test,flush=True)
    np.savez_compressed(R/"stress.npz",**out)
    
if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    arg.add_argument("--learner",choices=D["families"],default="lgb")
    arg.add_argument("--arm",choices=["base","full"],default="full")
    for k in ("objects","detections","hosts","out"):arg.add_argument("--"+k,type=Path)
    args=arg.parse_args()
    if args.check:
        replay()
        stress()
    else:
        if not all([args.objects,args.detections,args.out]):arg.error("Provide objects, detections and output")
        read=lambda f:pd.read_csv(f,index_col="object_id",float_precision="round_trip")
        ob=read(args.objects)
        det=pd.read_csv(args.detections,float_precision="round_trip")
        x,valid=raw(ob,det,read(args.hosts) if args.hosts else None)
        p,d=predict(load(args.learner+"__"+args.arm),x,valid)
        out=ob[["parent"]].copy()
        out[B.CL]=p
        out["decision"]=np.array(B.CL+["abstain"])[d]
        out.to_csv(args.out,mode="x")
