"""Offline as-of inference for research. Only explicitly timely channels may enter."""
from policy104 import *
from predict103 import intake
from functools import lru_cache
import argparse
@lru_cache(None)
def policies():
    return json.loads((R/"models.json").read_text())
@lru_cache(maxsize=32)
def predictors(item):
    return [joblib.load(V.model_path(*item,"pool"))]+[joblib.load(fitted(item,k)) for k in STAGES]
def rawscore(item,x,mask):
    a=matrix(x,cols(item[-1]))[mask]
    base,*binary=predictors(item)
    return np.column_stack([base.predict_proba(a)]+[m.predict_proba(a)[:,1] for m in binary])
def active_view(view,z):
    return np.where(z,view,"blind")
def probs(x,usable,z,name):
    fam,pop,view,arch,cal=name.split("__")
    p=np.full((len(z),3),np.nan)
    d=np.full(len(z),-1,dtype=int)
    limits=np.full(len(z),np.nan)
    act=active_view(view,z)
    for v in np.unique(act):
        u=usable&(act==v)
        if not u.any():continue
        k=policy(fam,arch,cal,pop,v)
        cfg=policies()[k]
        p[u],d[u]=infer(rawscore((fam,pop,v),x,u),k,cfg)
        limits[u]=cfg["cut"]
    return p,d,limits
def entropy(p):
    return -(p*np.log(p.clip(1e-12))).sum(-1)/np.log(3)
def output(data,name,parents,max_entropy=1.):
    x,usable,q,z=data
    p,d,lim=probs(x,usable,z,name)
    out=parents[["parent"]].copy()
    out[B.CL]=p
    out["entropy"]=entropy(p)
    out["view"]=np.where(usable,active_view(name.split("__")[2],z),"none")
    out["coverage"]=np.where(~usable,"unsupported",np.where(q,"well","sparse"))
    out["p_cc"]=p[:,1]+p[:,2]
    out["p_Ibc_given_cc"]=np.where(usable&(out.p_cc>0),divide(p[:,2],out.p_cc.values),np.nan)
    out["cut"]=lim
    out["decision"]=np.array(B.CL+["abstain"])[d]
    skip=usable&(out.entropy.values>max_entropy)
    out.loc[skip,"decision"]="abstain"
    out["reason"]=np.select([~usable,skip,lim>1],["insufficient visits","entropy limit","no qualifying Ibc cutoff"],default="fixed rule")
    return out

def replay():
    h,x,y,tr,te,f=roster()
    obj=pd.read_csv(B.V/"inputs/replay_hosts.csv",index_col=0,float_precision="round_trip")
    obs=pd.read_csv(B.V/"inputs/replay_detections.csv.gz",float_precision="round_trip")
    det=obs.assign(available_mjd=obs.mjd)
    test=obj.assign(asof_mjd=obs.mjd.max()+2,redshift_mjd=obs.mjd.min(),redshift_source="fixture",
               host_mjd=obs.mjd.min(),host_source="fixture")
    host=C.context(obj.index)
    now=intake(test,det,host)
    late=intake(test.assign(redshift_mjd=test.asof_mjd+1),det,host)
    nohost=intake(test.assign(host_source=""),det,host)
    assert not late[3].any() and np.isnan(late[0]["z"]).all() and np.isnan(nohost[0]["context"]).all()
    blank=intake(test,det.assign(available_mjd=obs.mjd.max()+10),host)
    assert output(blank,policy("lgb"),test).decision.eq("abstain").all()
    for args in [(test.assign(truth="Ia"),det),(test,det.assign(label=0)),(test,det.assign(available_mjd=det.mjd-1))]:
        try:intake(*args)
        except ValueError:pass
        else:raise AssertionError("Invalid inputs were accepted")
    for fam in FAMILIES:
        p0=output(late,policy(fam,view="full"),test)
        assert np.allclose(p0[B.CL],output(now,policy(fam),test)[B.CL],equal_nan=True)
    with np.load(R/"predictions.npz",allow_pickle=False) as a:
        ix=pd.Index(a["ids"]).get_indexer(test.index)
        assert min(ix)>=0
        p=a["p"];d=a["d"];names=list(a["keys"])
    full=({k:v[te] for k,v in x.items()},h.ok_gr.values[te],h.Q_D.values[te],h.redshift.gt(0).values[te])
    rows=[]
    for item in tasks():
        fam,pop,view=item
        for label,(data,valid,q,z),j in [("raw",now,ix),("checkpoint",full,np.arange(len(te))+len(tr))]:
            act=active_view(view,z)
            cache={}
            for v in np.unique(act):
                u=valid&(act==v)
                if u.any():cache[v]=u,rawscore((fam,pop,v),data,u)
            for arch,cal in ARMS:
                name=policy(fam,arch,cal,pop,view)
                i=names.index(name)
                pp=np.full((len(j),3),np.nan);dd=np.full(len(j),-1,int)
                for v,(u,raw) in cache.items():
                    k=policy(fam,arch,cal,pop,v)
                    pp[u],dd[u]=infer(raw,k,policies()[k])
                err=np.nanmax(abs(pp-p[i,j]))
                same=np.isclose(pp,p[i,j],rtol=0,atol=2.e-6,equal_nan=True).all(1)&(dd==d[i,j])
                assert same.all(),(name,label,err)
                rows.append(dict(source=label,key=name,n=len(j),passed=sum(same),max_diff=err))
    df=pd.DataFrame(rows);df.to_csv(R/"replay.csv",index=False)
    print(df.groupby("source").agg({"n":"sum","passed":"sum","max_diff":"max"}).to_string(),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--replay",action="store_true")
    ap.add_argument("--family",choices=FAMILIES,default="lgb")
    ap.add_argument("--view",choices=D["views"]["preserve"],default="blind")
    ap.add_argument("--arch",choices=["soft","hard","flat","direct"],default="soft")
    ap.add_argument("--cal",choices=["raw","temp","stage"],default="stage")
    ap.add_argument("--max-entropy",type=float,default=1.)
    for k in ("objects","detections","hosts","out"):ap.add_argument("--"+k,type=Path)
    args=ap.parse_args()
    if args.replay:
        if (R/"seal.json").exists():sealed()
        replay()
    else:
        if not (args.objects and args.detections and args.out):ap.error("Require --objects --detections --out")
        if (args.arch,args.cal) not in ARMS or not 0<=args.max_entropy<=1:ap.error("Invalid calibration or entropy range")
        sealed()
        read=lambda f:pd.read_csv(f,index_col="object_id",float_precision="round_trip")
        ob=read(args.objects)
        data=intake(ob,pd.read_csv(args.detections,float_precision="round_trip"),read(args.hosts) if args.hosts else None)
        name=policy(args.family,args.arch,args.cal,view=args.view)
        output(data,name,ob,args.max_entropy).to_csv(args.out,mode="x")
