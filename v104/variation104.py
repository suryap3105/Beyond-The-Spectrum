"""Generate blinded observation and decision perturbations with parent alignment."""
from predict104 import policies,probs,rawscore
from policy104 import *
from predict102 import extract
from concurrent.futures import ProcessPoolExecutor
MAIN=[("flat","temp"),("soft","stage"),("direct","stage")]
def measurement():
    h,x,y,tr,te,f=roster()
    curves=C.curves(h)
    use=h.ok_gr.values[te]
    ids=h.index[te[use]]
    ds=[curves[i][0] for i in ids]
    ebv=h.loc[ids].MWEBV.to_numpy(float)
    z=h.loc[ids].redshift.to_numpy(float)
    host=C.context(ids)
    frozen={k:v[te[use]] for k,v in x.items()}
    valid=np.ones(len(ds),bool)
    selected={"ids":ids.to_numpy(str)}
    rng=np.random.default_rng(104630)
    for k in range(24):
        vals=[]
        for d,mw in zip(ds,ebv):
            v=d.copy()
            v[:,2]+=rng.normal(size=len(v))*v[:,3]
            vals.append(B.summarize(v,mw))
        for fam in FAMILIES:
            selected[fam+str(k)]=rawscore((fam,"preserve","blind"),{"gr":np.stack(vals)},valid)
        if k%6==5:print("Flux perturbations",k+1,flush=True)
    np.savez_compressed(R/"flux.npz",**selected)
    results={"ids":ids.to_numpy(str)}
    for case in ["no_z","no_host","no_onset","z_up","z_down","dust03","dust06","thin"]:
        data=dict(frozen)
        known=z>0
        available=valid
        if case=="no_z":known=np.zeros(len(ds),bool)
        if case=="no_host":data["context"]=np.full_like(data["context"],np.nan)
        if case=="no_onset":data["onset"]=np.full_like(data["onset"],np.nan)
        if case=="thin":
            data["gr"]=frozen["thin"]
            available=h.loc[ids].ok_thin.values
        if case.startswith(("z_","dust")):
            dust=(.3 if case=="dust03" else .6)/3.1 if case.startswith("dust") else 0.
            scale= .001 if case=="z_up" else -.001 if case=="z_down" else 0.
            altered=np.where(known,z+scale,z)
            known=altered>0
            data=extract(ds,altered,ebv-dust,host)
            if dust:data["context"]=frozen["context"]
        for fam in FAMILIES:
            name=policy(fam,view="blind" if case=="thin" else "full")
            p,d,_=probs(data,available,known,name)
            results[fam+"_"+case+"_p"]=p
            results[fam+"_"+case+"_d"]=d
        print("Input",case,flush=True)
    np.savez_compressed(R/"challenges.npz",**results)
def recalibrate(fam):
    h,x,y,tr,te,f=roster()
    p=inputs((fam,"preserve","blind"),h,tr,te)
    ca,th=roles(f[tr],-1)
    c0,t0=np.flatnonzero(ca),np.flatnonzero(th)
    eligible=h.ok_gr.values[te]
    target=p["later"][eligible]
    result={"ids":h.index[te[eligible]].to_numpy(str)}
    rng=np.random.default_rng(104260)
    rows=[]
    for k in range(200):
        c=B.resample(rng,y[tr],c0)
        t=B.resample(rng,y[tr],t0)
        assert not np.intersect1d(c,t).size
        for arch,method in MAIN:
            name=policy(fam,arch,method)
            original=policies()[name]
            params=calibrate(p["oof"][c],y[tr[c]],arch,method)
            for mode in ["calibration","cutoff","joint"]:
                par=original["params"] if mode=="cutoff" else params
                if mode=="calibration":cut=original["cut"]
                else:cut=threshold(y[tr[t]],forecast(p["oof"][t],arch,method,par),arch)
                score=forecast(target,arch,method,par)
                call=decision(score,arch,cut)
                prefix=arch+"_"+mode
                if mode!="cutoff":
                    result.setdefault(prefix+"_p",[]).append(score[:,2])
                result.setdefault(prefix+"_d",[]).append(call.astype("i1"))
                rows.append(dict(family=fam,arch=arch,mode=mode,draw=k,cut=cut,no_call=cut>1,pars=json.dumps(par)))
        if k%50==49:print(fam,"role resamples",k+1,flush=True)
    pd.DataFrame(rows).to_csv(R/("roles_"+fam+".csv"),index=False)
    np.savez_compressed(R/("roles_"+fam+".npz"),**result)
def main():
    with ProcessPoolExecutor(3) as ex:
        work=[ex.submit(recalibrate,fam) for fam in FAMILIES]+[ex.submit(measurement)]
        for w in work:w.result()
if __name__=="__main__":main()
