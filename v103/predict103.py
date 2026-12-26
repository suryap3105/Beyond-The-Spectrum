"""Offline inference with as-of input enforcement. No outcomes required."""
from core103 import *
from cal103 import applycal,decide,key,candidate
from predict102 import raw as physical_raw
import argparse
from functools import lru_cache
@lru_cache(None)
def policies():
    return json.loads((R/"policies.json").read_text())
@lru_cache(maxsize=12)
def estimator(fam,pop,view,branch):
    src=model_path(fam,pop,view,branch)
    if not src.exists():raise ValueError("Missing estimator "+src.name)
    return joblib.load(src)
@lru_cache(None)
def fallback():
    rows=pd.read_csv(R/"fits.csv")
    return {(r["name"],r["branch"]) for _,r in rows[rows.fallback&rows.exclusion.eq(0)].iterrows()}
def predict(x,usable,q,z_ok,name):
    fam,pop,view,route,method,rule,role=name.split("__")
    out=np.full((len(q),3),np.nan)
    d=np.full(len(q),-1,int)
    paths=np.full(len(q),"abstain_insufficient",object)
    threshold=np.full(len(q),np.nan)
    available=np.where(z_ok,view,"blind")
    for active in np.unique(available):
        j=usable&(available==active)
        if not j.any():continue
        meta=policies()[key(fam,pop,active,route,method,rule,role)]
        a=matrix(x,D["features"][active])
        for flag,label in enumerate(["sparse","well"]):
            sel=j&(q==flag)
            if not sel.any():continue
            back=(sname(fam,pop,active),label) in fallback()
            branch=label if route=="split" and not back else "pool"
            raw=estimator(fam,pop,active,branch).predict_proba(a[sel])
            out[sel]=applycal(raw,q[sel],method,meta["params"])
            d[sel]=decide(out[sel],q[sel],meta["cut"])
            threshold[sel]=meta["cut"][flag]
            paths[sel]="/".join([active,label,branch])
    return out,d,paths,threshold
def known_at(obj,field):
    dates=pd.to_numeric(obj.get(field+"_mjd",pd.Series(np.nan,index=obj.index)),errors="coerce")
    src=obj.get(field+"_source",pd.Series("",index=obj.index)).fillna("").astype(str).str.strip()
    return dates.gt(0)&dates.le(obj.asof_mjd)&src.ne("")
def intake(objects,visits,hosts=None):
    allowed={"parent","redshift","MWEBV","ra","dec","asof_mjd","redshift_mjd","redshift_source","host_mjd","host_source"}
    if not {"parent","asof_mjd","MWEBV"}<=set(objects) or set(objects)-allowed:
        raise ValueError("Check object schema")
    if not np.isfinite(objects.asof_mjd).all() or not objects.asof_mjd.gt(0).all():raise ValueError("Invalid as-of date")
    if set(visits)!={"object_id","mjd","band","flux","error","available_mjd"} or not set(visits.object_id)<=set(objects.index):
        raise ValueError("Check detections schema")
    if not np.isfinite(visits[["mjd","available_mjd"]]).all().all() or (visits.available_mjd<visits.mjd).any():
        raise ValueError("Require ordered exposure and receipt dates")
    ok=visits.available_mjd.le(visits.object_id.map(objects.asof_mjd))
    obs=visits[ok].drop(columns="available_mjd")
    z=objects.get("redshift",pd.Series(np.nan,index=objects.index))
    hasz=known_at(objects,"redshift")&z.gt(0)&np.isfinite(z)
    use=objects[["parent","MWEBV"]].assign(redshift=z.where(hasz))
    hostok=known_at(objects,"host")&hasz
    if hosts is not None:
        if set(hosts)!=set(C.HOST) or not hosts.index.is_unique or not set(hosts.index)<=set(objects.index):
            raise ValueError("Supply accepted host rows only")
        hosts=hosts.reindex(objects.index).where(hostok,axis=0)
    x,valid=physical_raw(use,obs,hosts)
    x["mask"]=np.isfinite(matrix(x,"+".join(C.BLOCKS))).astype("f4")
    q=[]
    for oid in objects.index:
        v=obs[obs.object_id.eq(oid)]
        d=np.column_stack([v.mjd,v.band.map({"g":0,"r":1}),v.flux,v.error]).astype(float)
        clipped,flag=B.clip(np.unique(d,axis=0))
        assert flag==qd(clipped)
        q.append(flag)
    return x,valid,np.array(q,bool),hasz.to_numpy()
def replay():
    h,x,y,tr,te,f=roster()
    obj=pd.read_csv(B.V/"inputs/replay_hosts.csv",index_col=0,float_precision="round_trip")
    obs=pd.read_csv(B.V/"inputs/replay_detections.csv.gz",float_precision="round_trip")
    # Synthetic receipt times exercise branches only. They confer no prospective credit.
    visits=obs.assign(available_mjd=obs.mjd)
    fake=obj.assign(asof_mjd=obs.mjd.max()+2,redshift_mjd=obs.mjd.min(),redshift_source="test",
                      host_mjd=obs.mjd.min(),host_source="test")
    host=C.context(obj.index)
    actual=intake(fake,visits,host)
    hidden=intake(fake.assign(redshift_mjd=fake.asof_mjd+1),visits,host)
    unverified=intake(fake.assign(redshift_source="",host_source=""),visits,host)
    assert not hidden[3].any() and not unverified[3].any()
    assert np.isnan(hidden[0]["z"]).all() and np.isnan(hidden[0]["context"]).all()
    nohost=intake(fake.assign(host_mjd=fake.asof_mjd+1),visits,host)
    assert np.isnan(nohost[0]["context"]).all()
    empty=intake(fake,visits.assign(available_mjd=obs.mjd.max()+10),host)
    assert not empty[1].any() and (predict(*empty,candidate("lgb"))[1]==-1).all()
    for args in [(fake.assign(truth="Ia"),visits),(fake,visits.assign(truth="Ia")),
                 (fake,visits.assign(available_mjd=visits.mjd-1)),(fake,visits.assign(error=0))]:
        try:intake(*args)
        except ValueError:pass
        else:raise AssertionError("Invalid or future input accepted")
    checks=[];paths=[]
    with np.load(R/"forecast.npz",allow_pickle=False) as a:
        j=pd.Index(a["ids"]).get_indexer(obj.index)
        assert min(j)>=0 and np.array_equal(actual[2],h.loc[obj.index].Q_D)
        p,d,keys=a["p"],a["d"],a["keys"]
        assert np.array_equal(a["ids"][len(tr):],h.index[te])
        for fam in D["families"]:
            for args in [hidden,unverified]:
                zz=predict(*args,candidate(fam,"full"))[0]
                assert np.allclose(zz,predict(*args,candidate(fam))[0],equal_nan=True)
        late=({k:v[te] for k,v in x.items()},h.ok_gr.values[te],h.Q_D.values[te],h.redshift.gt(0).values[te])
        for i,name in enumerate(keys):
            fam,pop,view,route,method,rule,roles=name.split("__")
            if method!="partial" or rule!="guarded" or roles!="dated":
                if name!=key(fam):continue
            for src,args,ix in [("raw",actual,j),("checkpoint",late,np.arange(len(tr),len(tr)+len(te)))]:
                pp,dd,path,t=predict(*args,name)
                good=np.isclose(pp,p[i,ix],atol=2.e-6,rtol=0,equal_nan=True).all(1)
                err=np.nanmax(abs(pp-p[i,ix]))
                assert good.all() and np.array_equal(dd,d[i,ix]),(name,src,err)
                checks.append(dict(key=name,source=src,n=len(good),passed=sum(good),max_error=err))
                if src=="checkpoint" and name in (candidate(fam),candidate(fam,"base"),key(fam)):
                    path[~late[1]&h.ok_force.values[te]]="abstain_forced_only"
                    paths.append(pd.DataFrame(dict(object_id=h.index[te],key=name,route=path,threshold=t,decision=dd)))
    df=pd.DataFrame(checks)
    df.to_csv(R/"replay.csv",index=False)
    pd.concat(paths).to_csv(R/"decisions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(df.groupby("source").agg({"n":"sum","passed":"sum","max_error":"max"}).to_string())
def seal():
    files=[HERE/k for k in ["core103.py","train103.py","cal103.py","predict103.py","design.json"]]+[PRE/"reproduction.json"]
    files+=list(M.glob("*.joblib"))+list(RAW.glob("*"))
    files+=[R/k for k in ["fits.csv","roles.csv","routes.csv","arms.csv","calibration_fits.csv","policies.json","forecast.npz","replay.csv","decisions.csv.gz"]]
    assert all(p.is_file() for p in files)
    (R/"seal.json").write_text(json.dumps(dict(sha256={p.relative_to(HERE.parent).as_posix():B.sha(p) for p in files}),indent=1))
    print("Verified",checkseal(),"sealed items")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--family",choices=D["families"],default="lgb")
    parser.add_argument("--view",choices=D["features"],default="blind")
    parser.add_argument("--control",action="store_true")
    for k in ["objects","detections","hosts","out"]:parser.add_argument("--"+k,type=Path)
    args=parser.parse_args()
    if args.replay:
        if (R/"seal.json").exists():checkseal()
        replay()
        if args.seal:seal()
    else:
        if not (args.objects and args.detections and args.out):parser.error("Supply objects, detections and out")
        checkseal()
        read=lambda f:pd.read_csv(f,index_col="object_id",float_precision="round_trip")
        obj=read(args.objects)
        ds=pd.read_csv(args.detections,float_precision="round_trip")
        data=intake(obj,ds,read(args.hosts) if args.hosts else None)
        name=key(args.family,view=args.view) if args.control else candidate(args.family,args.view)
        p,d,path,t=predict(*data,name)
        out=obj[["parent"]].copy()
        out[B.CL]=p
        out["decision"]=np.array(B.CL+["abstain"])[d]
        out["route"]=path
        out["threshold"]=t
        out.to_csv(args.out,mode="x")
