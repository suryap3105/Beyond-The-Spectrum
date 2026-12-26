"""Development inputs, chronological training and out-of-fold calibration for R2."""
from pathlib import Path
import sys,json,tempfile,time
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"R1"))
from base import development,check_input,sha,git,require,np,pd,read,save,write,utc,rate,md,ci,weights,wilson
import learning as ml
from augment import examples
from protocol import before,rolling
from capacity import selection,metric,show

CFG="configs/R2_failed_fits.json"
PIN="367486b8c2b46a53a11db0597e9f280d03909859dc0b7bb342a850fb4e6741ce"
REG="51051c80d3d89a55d15c4699e0155a5634b7e9bf"
require(sha(CFG)==PIN,"R2 design mismatch")
D=json.loads(Path(CFG).read_text())
YEARS=[D["diagnostic"],*D["years"]]
SEED=D["seed"]; REP=D["bootstrap"]; K=D["K"]
OUT=ROOT/"R2/evidence"
COPIES=[
"5696a79a366c992633275d64b113bd5bbc6ce5d5da72fdb0d02302c121d6cac8",
"921ee1103a078284e8c61b3c1250c925b73fd8cce956a6aac279d54947db267e",
"71113fda50afa525a45ebfa4ad9ebd87081c7ff4b4da0328011768a6bc593485",
"a1357ee9118c03cf70505a1befdecf41abed5a71255f94cd972567a36572adcc",
"0bfe99bc2e5feab6ce8f38415cc26ece4086e5cb9bfc51758eea01488e1616c2"]
def verify():
    for name in (CFG,D["plan"]):
        require(git("hash-object",name)==git("rev-parse",REG+":"+name),name)
    require(not git("diff","--name-only","--no-renames","--diff-filter=MDTUXB",D["base"]),"Pre-R2 change")
    require(not git("status","--porcelain","--","R2/*.py"),"Commit scripts before execution")
    require(sha("configs/R1_design.json")==D["R1_sha256"],"R1 design mismatch")
    require(ml.SEED==SEED and ml.GRID==list(map(tuple,D["tuning"])) and list(ml.POOL)==D["years"],"Training constants")
    require(json.loads(Path("results/chosen.json").read_text())==dict(champion="dropout",options=["dropout"],calibrate=True),"Incumbent")
    require(json.loads(Path("R1/evidence/age/rule.json").read_text())["age_triggered"],"Registry trigger")
@contextmanager
def run(task):
    verify()
    tmp=ROOT/"runs/tmp"
    tmp.mkdir(exist_ok=True,parents=True)
    path=(OUT if "--record" in sys.argv else Path(tempfile.mkdtemp(prefix="r2-",dir=tmp)))/task
    path.mkdir(parents=True,exist_ok=False)
    receipt=dict(task=task,utc=utc(),commit=git("rev-parse","HEAD"),sha256=PIN,config=CFG,seed=SEED)
    print(path,flush=True); start=time.monotonic()
    try:
        yield path
        receipt["status"]="ok"
    except BaseException as e:
        receipt["status"]=repr(e)[:450]
        raise
    finally:
        receipt["runtime_seconds"]=round(time.monotonic()-start,3)
        write(path/"run.json",json.dumps(receipt,indent=2))
def basic(v):
    out={}
    for band,key in enumerate("gr"):
        a=v[v[:,1]==band]
        times,start,count=np.unique(a[:,0],return_index=True,return_counts=True)
        out[key+"_detections"]=len(a)
        out[key+"_epochs"]=len(times)
        span=mag=day=np.nan
        if len(times)>=2:
            vals=a[:,4] if len(times)==len(a) else np.array([np.median(a[i:i+n,4]) for i,n in zip(start,count)])
            ix=np.argmin(vals)
            span=times[-1]-times[0];mag=vals[ix];day=times[ix]-v[0,0]
        out.update({key+"_observed_span":span,key+"_brightest_mag":mag,key+"_brightest_day":day})
    return out
def enhance(frame,summary):
    require(frame.index.equals(summary.index),"Misaligned observations")
    x=pd.concat([frame,summary],axis=1)
    for b in "gr":
        k=b+"_"; status=x[k+"status"]
        require(status.isin(["ok",*D["A_per_band"][:3]]).all(),"Unknown status")
        require((x[k+"epochs"]<7).eq(status.eq("few_epochs")).all(),"Deletion epochs")
        require(x[k+"success"].eq(status.eq("ok")).all(),"Success code")
        for reason in D["A_per_band"][:3]:x[k+reason]=status.eq(reason).astype(int)
        params=[c for c in ml.fields(False) if c.startswith(k) and c!=k+"success" and not c.startswith("g_minus")]
        require(x.loc[status.ne("ok"),params].isna().all().all(),"Imputed fit")
        for item in ["observed_span","brightest_mag","brightest_day"]:
            require(x[k+item].isna().eq(x[k+"epochs"]<2).all(),"Basic support")
    return x
def additions(name):return [b+"_"+item for b in "gr" for item in D[name+"_per_band"]]
def columns(changes):return list(dict.fromkeys(ml.fields(False)+[c for name in changes for c in additions(name)]))
def prepare(out):
    t,dev,matched=development()
    x=ml.read_features()
    obs=pd.read_parquet("data/processed/development.parquet",columns=["parent","mjd","pid","band","flux","sigma","magpsf","trigger","peak_year","oid","family"])
    require(obs.peak_year.le(2023).all() and obs.mjd.sub(obs.trigger).between(0,D["deadline"]).all(),"Observation window")
    require(obs.groupby("parent").mjd.min().eq(x.trigger).all() and obs.groupby("parent").mjd.max().eq(x["last"]).all(),"Observation bounds")
    require(np.isfinite(obs[["magpsf","mjd"]]).all().all(),"Invalid photometry")
    v={p:s[["mjd","band","flux","sigma","magpsf"]].to_numpy(float) for p,s in obs.sort_values(["parent","mjd","pid"]).groupby("parent")}
    z=pd.DataFrame.from_dict({p:basic(a) for p,a in v.items()},orient="index").rename_axis("parent")
    x=enhance(x,z)
    r1=read(Path("R1/evidence/feasibility"),"support_by_parent").set_index("parent").sort_index()
    for b in "gr":require(x[b+"_epochs"].eq(r1[b+"_epochs"]).all(),"R1 support")
    q=r1.loc[matched.index]
    require(len(q)==397 and q.both_basic.all() and q.bands.lt(2).sum()==193 and q.loc[q.bands.lt(2),"complete_shape"].sum()==1,"R1 reason")
    require(x.loc[matched.index,additions("B")].notna().all().all(),"B support")
    save(out,"basic",z.reset_index())
    tables={};logs=[]
    for yr,ids,val,purge in rolling(obs):
        f,g=ml.sets(x,yr)
        require(f.index.equals(ids) and g.index.equals(val),"Embargo")
        path=f"data/processed/train_copies_{yr}.parquet"
        require(sha(path)==COPIES[YEARS.index(yr)],"Copy digest")
        cp=pd.read_parquet(path)
        vals=[(p,basic(a)) for p,a in examples(v,f,yr)]
        keys=[p+"#"+str(i) for p,i in zip(cp.parent,cp["copy"])]
        require(keys==[p for p,_ in vals] and len(keys)==len(set(keys))==3*len(f),"Original copy order")
        cp=enhance(cp,pd.DataFrame([v0 for _,v0 in vals]))
        cp=cp.set_index("parent").join(f[["y","family"]],validate="many_to_one")
        train=pd.concat([f,cp])
        require(train.groupby(level=0).size().eq(4).all() and set(train.index)==set(f.index),"Augmentation")
        require(not set(obs.loc[obs.parent.isin(ids),"pid"])&set(obs.loc[obs.parent.isin(val),"pid"]),"Shared exposure")
        logs.append(dict(fold=yr,train=len(f),train_Ibc=int(f.y.sum()),rows=len(train),copies=len(cp),embargoed=len(purge),validation=len(g),
            Ibc=int(g.y.sum()),boundary=before(yr),last_train=f["last"].max(),first_validation=g.trigger.min(),copy_sha256=sha(path),
            missing_g_basic=int(cp.g_brightest_mag.isna().sum()),missing_r_basic=int(cp.r_brightest_mag.isna().sum())))
        tables[yr]=train
    save(out,"folds",logs)
    return t.loc[t.fold.isin(YEARS)].copy(),x,tables

def quantize(a):
    return np.array([float("%.15g"%v) for v in a])
def ranker(name,changes,x,tables,out):
    cols=columns(changes)
    history=pd.DataFrame(columns=[str(k) for k in ml.GRID],dtype=float)
    raw=[];log=[]
    for year in YEARS:
        fit,val=ml.sets(x,year)
        chosen,n=ml.tune(fit,history,ml.GRID)
        frame=pd.DataFrame(index=val.index)
        for k in ml.GRID:
            model=ml.train_model(tables[year],cols,k,"Ibc")
            require(model.feature_name()==cols,"Unexpected predictors")
            frame[str(k)]=model.predict(val[cols].to_numpy(float),num_threads=1)
            log.append(dict(model=name,fold=year,train=len(fit),rows=len(tables[year]),inner=n,leaves=k[0],rounds=k[1],selected=k==chosen))
        history=pd.concat([history,frame])
        raw.append(frame[str(chosen)])
    save(out,"tuning_"+name,log)
    save(out,"inner_"+name,history.reset_index())
    write(out/("features_"+name+".json"),json.dumps(cols,indent=2))
    s=pd.concat(raw).sort_index()
    return pd.Series(quantize(s.to_numpy()),index=s.index)
def forecasts(t,x,raw,name,out):
    z=t[["fold","y","bands","registry_screen","unmatched_exact"]].copy()
    z["covered"]=z.bands.eq(2) if name=="C" else True
    z["raw"]=raw.where(z.covered)
    require(z.raw.notna().equals(z.covered) and z.raw.dropna().between(0,1).all(),"Coverage")
    z["platt"]=np.nan
    logs=[]
    for year in YEARS:
        fit,_=ml.sets(x,year)
        prev=ml.previous(fit,z[z.covered])
        require(prev.empty or (prev.fold.ge(2020)&prev.fold.lt(year)).all(),"OOF only")
        cal=ml.calibration(prev)
        now=z.fold.eq(year)&z.covered
        z.loc[now,"platt"]=quantize(ml.transform(z.loc[now,"raw"].to_numpy(),cal))
        logs.append(dict(model=name,fold=year,prior_year=prev.fold.max(),prior_n=len(prev),prior_Ibc=int(prev.y.sum()),
            latest_mjd=fit.loc[prev.index,"last"].max(),boundary=before(year),slope=cal[0] if cal else None,
            intercept=cal[1] if cal else None,identity=cal is None,covered=int(now.sum())))
    require(z.platt.notna().equals(z.covered),"Missing forecasts")
    save(out,"calibration_"+name,logs)
    save(out,"predictions_"+name,z.reset_index())
    return z
def incumbent(t,x,tables,out):
    raw=ranker("original",[],x,tables,out)
    require(raw.index.equals(t.index) and np.array_equal(raw,t.final_raw),"Archived raw score replay")
    a=forecasts(t,x,raw,"original",out)
    require(np.allclose(a.platt,t.final_prob,atol=1e-13,rtol=0),"Archived Platt replay")
    require(np.array_equal(a.platt,t.final_prob),"Archived Platt precision")
    print("Incumbent replay exact",len(a),flush=True)
    return a
if __name__=="__main__":
    with run("preflight") as out:
        incumbent(*prepare(out),out)
