"""Research scoring and sealed forecasts for the earlier retrospective archive. Never enroll V11 cases."""
from assess import *
from functools import lru_cache
import argparse
M=R/'research'
@lru_cache(None)
def getmodels(pop,m):
    return joblib.load(M/f'{pop}_{m}.joblib')
def raw_input(objects,obs):
    base={"parent","MWEBV","asof_mjd"}
    labels={"redshift","redshift_mjd","redshift_source","redshift_sigma"}
    near={"near_gr","near_ri","near_r","offset","star_score","host_mjd","host_source"}
    if not base<=set(objects) or set(objects)-base-labels-near:raise ValueError('Invalid object inputs')
    if not objects.index.is_unique or not objects.parent.is_unique or objects.parent.isna().any() or objects.index.hasnans:raise ValueError('Identity')
    if not np.isfinite(objects[["asof_mjd","MWEBV"]]).all().all() or not objects.asof_mjd.gt(0).all() or not objects.MWEBV.between(0,4).all():raise ValueError('Timing or extinction')
    if set(obs)!={"object_id","mjd","available_mjd","band","flux","error"} or not set(obs.object_id)<=set(objects.index):raise ValueError('Invalid detection fields')
    if not (obs.band.isin(['g','r']).all() and np.isfinite(obs[['mjd','flux','error','available_mjd']]).all().all()
            and (obs.available_mjd>=obs.mjd).all() and obs.error.gt(0).all()):raise ValueError('Invalid detections or receipt times')
    ob=obs[obs.available_mjd<=obs.object_id.map(objects.asof_mjd)]
    def valid(label):
        dates=pd.to_numeric(objects.get(label+"_mjd",pd.Series(np.nan,index=objects.index)),errors="coerce")
        src=objects.get(label+"_source",pd.Series("",index=objects.index)).fillna("").astype(str).str.strip().str.lower()
        return dates.gt(0)&dates.le(objects.asof_mjd)&~src.isin(["","unknown","none","nan","n/a"])
    z=np.full(len(objects),np.nan);ctx=np.full((len(objects),5),np.nan)
    if "redshift" in objects:
        zv=pd.to_numeric(objects.redshift,errors="coerce")
        ok=valid('redshift')&zv.gt(0)&np.isfinite(zv)
        z[ok]=zv[ok]
    if near<=set(objects):
        a=objects[['near_gr','near_ri','near_r','offset','star_score']].apply(pd.to_numeric,errors="coerce")
        ok=valid("host")&np.isfinite(a).all(1)&a.offset.between(0,5)&a.star_score.between(0,.5)
        ok&=a.near_r.between(10,25)&(a.near_r+a.near_gr).between(10,25)&(a.near_r-a.near_ri).between(10,25)
        ctx[ok]=a.values[ok]
    ds=[]
    for oid in objects.index:
        v=ob[ob.object_id==oid]
        d=np.column_stack([v.mjd,v.band.map({"g":0,"r":1}),v.flux,v.error]).astype(float)
        ds.append(np.ascontiguousarray(B.clip(np.unique(d,axis=0))[0],float))
    x=block(ds,objects.MWEBV.values,z,ctx)
    if 'redshift_sigma' in objects:
        sigma=pd.to_numeric(objects.redshift_sigma,errors="coerce").values
        use=np.isfinite(z)&np.isfinite(sigma)
        if (sigma[use]<0).any():raise ValueError("Invalid redshift uncertainty")
        x['lum'][use,3]*=sigma[use]/.001
    return x
def apply(a,pop='survey',view=3,arch=0):
    pars=json.loads((M/'parameters.json').read_text())
    n=len(a['ok']);result=np.full((n,4),np.nan);result[:,3]=-1
    route=np.full(n,view)
    if view==15:route=3+4*np.isfinite(a['distance'][:,0]).astype(int)+8*np.isfinite(a['near'][:,0]).astype(int)
    route[~a['ok']]=-1
    for m in np.unique(route[route>=0]):
        j=route==m
        key=name('lgb',pop,m,arch)
        raw=forecast(getmodels(pop,m),mat(a,m)[j])
        p,d=score(raw,np.zeros(sum(j),bool),arch,np.array(pars[key]['parameters']))
        result[j]=np.column_stack([p,d])
    return result,route
def build():
    C.verify(R/'plan.json')
    h=read();a=load();y=h.truth.map(B.codes).to_numpy(int)
    M.mkdir(exist_ok=True)
    # The last two branches are used only when genuine independently timed contextual inputs are present.
    opts=[('dated',0),('preserve',0),('survey',0),('survey',3),('survey',7),('survey',11),('survey',15)]
    pars={}
    for pop,m in opts:
        direct=m in (0,3,15)
        raw=np.full((len(h),6),np.nan)
        X=mat(a,m)
        for k,path in enumerate(outfiles()):
            with np.load(path) as fit:
                j=fit["ids"]
                if direct:raw[j]=fit[tag(pop,m)+"_raw"]
                else:raw[j]=forecast(joblib.load(OUT/f"model_{k}_{m}.joblib"),X[j])
        t,w,_,_=sampling(h,np.flatnonzero(h.clean.values),pop)
        assert h.clean.values[t].all()
        models=fitmodel('lgb',X,y,t,w,105066,direct)
        joblib.dump(models,M/f'{pop}_{m}.joblib',compress=1)
        use=h.clean.values&h.dated.values
        ca=np.flatnonzero(use&(h.fold.values<2));th=np.flatnonzero(use&(h.fold.values>=2))
        ids=np.r_[ca,th]
        assert not np.intersect1d(ca,th).size and np.isfinite(raw[ids]).all()
        for arch in ([0,3] if direct else [0]):
            parameter=calibrate(raw[ids],y[ids],h.Q_D.values[ids],len(ca),len(th),arch)
            pars[name('lgb',pop,m,arch)]=dict(n=len(t),Ibc=int(sum(y[t]==2)),parameters=parameter.tolist(),cal=len(ca),cut=len(th))
    (M/'parameters.json').write_text(json.dumps(pars,allow_nan=False,indent=1))
    full,_,unseen,te=B.dataset()
    assert (unseen[te]<0).all() and not set(full.parent.values[te])&set(h.parent)
    v=C.curves(full)
    x=block([np.ascontiguousarray(v[oid][0],float) for oid in full.index[te]],full.MWEBV.values[te],np.full(len(te),np.nan),np.full((len(te),5),np.nan))
    assert np.array_equal(x['ok'],full.ok_gr.values[te])
    scores={}
    for pop,m in opts[:4]:
        for arch in (0,3):scores[name('lgb',pop,m,arch)]=apply(x,pop,m,arch)[0]
    assert np.allclose(apply(x,view=15)[0],scores[tag("survey",3)],equal_nan=True)
    np.savez_compressed(M/'unlabelled.npz',ids=full.index[te].to_numpy(str),**scores)
    replay(full,te,scores)
    sources=[R/'plan.json',P/'research.py',P/'assess.py',P/'later.py',*outfiles(),*M.glob('*')]
    C.lock(R/'forecast_seal.json',sources)
    print('Locked',C.verify(R/'forecast_seal.json'),'forecast dependencies and eight unlabelled prediction sets',flush=True)
def replay(full,te,scores):
    ob=pd.read_csv(B.V/'inputs/replay_hosts.csv',index_col=0,float_precision="round_trip")
    det=pd.read_csv(B.V/'inputs/replay_detections.csv.gz',float_precision="round_trip")
    times=det.mjd.max()+1.
    obj=ob[['parent','MWEBV']].assign(asof_mjd=times)
    visits=det.assign(available_mjd=det.mjd)
    raw=raw_input(obj,visits)
    later=raw_input(obj,visits.assign(available_mjd=times+1))
    assert not later['ok'].any() and (apply(later)[0][:,3]==-1).all()
    fixture=obj.assign(redshift=.05,redshift_mjd=times-1,redshift_source='fixture',host_mjd=times-1,host_source='fixture',
                       near_gr=.5,near_ri=.1,near_r=18.,offset=2.,star_score=.1)
    for z,h in itertools.product([0,1],repeat=2):
        f=fixture.assign(redshift_mjd=times+(1 if not z else -1),host_source='fixture' if h else 'unknown')
        arr=raw_input(f,visits);pred,path=apply(arr,view=15)
        assert (path[raw['ok']]==3+4*z+8*h).all()
        if not z and not h:assert np.allclose(pred,apply(raw)[0],equal_nan=True)
    for oo,vv in [(obj.assign(truth='Ia'),visits),(obj,visits.assign(error=-1.)),(obj,visits.assign(available_mjd=visits.mjd-1))]:
        try:raw_input(oo,vv)
        except ValueError:pass
        else:raise ValueError('Invalid fixture accepted')
    ix=full.index[te].get_indexer(obj.index);assert min(ix)>=0
    results=[]
    for key,item in scores.items():
        _,pop,m,arch=key.split('_')
        check,_=apply(raw,pop,int(m),0 if arch=="flat" else 3)
        ok=np.isclose(check,item[ix],atol=2e-6,rtol=0,equal_nan=True).all(1)
        assert ok.all(),key
        results.append(dict(key=key,n=len(ix),matched=sum(ok),maximum=np.nanmax(abs(check-item[ix]))))
    pd.DataFrame(results).to_csv(M/'replay.csv',index=False)
    print('Raw replay',len(ix)*len(scores),'and as-of tests passed',flush=True)
def cli():
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--objects",type=Path);parser.add_argument("--detections",type=Path);parser.add_argument("--out",type=Path)
    parser.add_argument("--view",choices=['gr','observer','timed'],default='observer')
    args=parser.parse_args()
    if args.build:
        if (R/'forecast_seal.json').exists():raise FileExistsError('Already sealed')
        build();return
    C.verify(R/'plan.json');C.verify(R/'forecast_seal.json')
    if not (args.objects and args.detections and args.out):raise ValueError("Supply objects, detections and out")
    obj=pd.read_csv(args.objects,index_col='object_id',float_precision='round_trip')
    det=pd.read_csv(args.detections,float_precision='round_trip')
    a=raw_input(obj,det);v,path=apply(a,view={'gr':0,'observer':3,'timed':15}[args.view])
    out=obj[['parent']].copy()
    out[B.CL]=v[:,:3];out['decision']=np.array(B.CL+['abstain'])[v[:,3].astype(int)]
    out['mask']=path;out['research_only']=True
    out.to_csv(args.out,mode="x")
if __name__=='__main__':cli()
