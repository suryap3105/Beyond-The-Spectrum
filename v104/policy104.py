"""Nested calibration, fixed historical cuts and three-class composition."""
from base104 import *
ARMS=[(a,c) for a in ("flat","soft","direct","hard") for c in ("raw","temp","stage") if (a,c)!=("hard","temp")]
def divide(a,b):
    return np.divide(a,b,out=np.full_like(a,.5),where=b>0)
def binp(a):
    return np.column_stack((1.-a,a))
def factors(raw,arch):
    if arch=="direct":
        return raw[:,5],divide(raw[:,1],raw[:,0]+raw[:,1])
    if arch=="flat":
        return raw[:,1]+raw[:,2],divide(raw[:,2],raw[:,1]+raw[:,2])
    if arch in ("soft","hard"):return raw[:,3],raw[:,4]
    raise ValueError(arch)
def product(a,b,arch):
    if arch=="direct":return np.column_stack(((1-a)*(1-b),(1-a)*b,a))
    return np.column_stack((1-a,a*(1-b),a*b))
def calibrate(raw,y,arch,cal):
    if cal=="raw":return []
    if cal=="temp":
        initial=raw[:,:3] if arch=="flat" else product(*factors(raw,arch),arch)
        return [float(B.temperature(y,initial))]
    if cal!="stage":raise ValueError(cal)
    a,b=factors(raw,arch)
    if arch=="direct":
        label=(y==2);valid=~label;second=(y==1)
    else:
        label=(y!=0);valid=label;second=(y==2)
    return [float(B.temperature(label.astype(int),binp(a))),
            float(B.temperature(second[valid].astype(int),binp(b[valid])))]
def forecast(raw,arch,cal,pars):
    a,b=factors(raw,arch)
    if cal=="stage":
        a=B.calibrated(binp(a),pars[0])[:,1]
        b=B.calibrated(binp(b),pars[1])[:,1]
        return product(a,b,arch)
    p=raw[:,:3].copy() if arch=="flat" else product(a,b,arch)
    return B.calibrated(p,pars[0]) if cal=="temp" else p
def ranking(p,arch):
    if arch!="hard":return p[:,2]
    cc=p[:,1]+p[:,2]
    return np.where(cc>=.5,divide(p[:,2],cc),-1.)
def threshold(t,p,arch):
    v=ranking(p,arch)
    cut=float(B.cutoff(t,v))
    if arch=="hard" and cut<0:return float(np.nextafter(1.,np.inf))
    return cut
def decision(p,arch,cut):
    if arch!="hard":return B.decisions(p,cut)
    return np.where(p[:,1]+p[:,2]<.5,0,np.where(ranking(p,arch)>=cut,2,1))
def infer(raw,name,config):
    _,_,_,arch,cal=name.split("__")
    prob=forecast(raw,arch,cal,config["params"])
    return prob,decision(prob,arch,config["cut"])
def nested():
    h,x,y,tr,te,f=roster()
    ids=np.r_[tr,te]
    valid=h.ok_gr.values
    meta=h.redshift.gt(0).values
    pred={};dec={};models={};rows=[];checks=[]
    with np.load(V.R/"forecast.npz",allow_pickle=False) as old:
        assert np.array_equal(h.index[ids],old["ids"])
        names=list(old["keys"]);p0,d0=old["p"],old["d"]
    for item in tasks():
        fam,pop,view=item
        a=inputs(item,h,tr,te)
        active=meta if view!="blind" else np.ones(len(h),bool)
        for arch,cal in ARMS:
            name=policy(fam,arch,cal,pop,view)
            if view=="blind":
                pred[name]=np.full((len(ids),3),np.nan)
                dec[name]=np.full(len(ids),-1,np.int8)
            else:
                blind=policy(fam,arch,cal,pop)
                pred[name]=pred[blind].copy()
                dec[name]=dec[blind].copy()
            for k in range(-1,5):
                c,t=roles(f[tr],k)
                c&=active[tr];t&=active[tr]
                assert not (c&t).any() and k not in f[tr[c|t]]
                inner=a["oof"] if k<0 else a["inner"][k]
                if k==-1:
                    u=valid[te]&active[te]
                    j=np.flatnonzero(u)+len(tr)
                    raw=a["later"][u]
                else:
                    j=np.flatnonzero((f[tr]==k)&active[tr])
                    raw=a["oof"][j]
                assert np.isfinite(raw).all() and np.isfinite(inner[c|t]).all()
                params=calibrate(inner[c],y[tr[c]],arch,cal)
                pt=forecast(inner[t],arch,cal,params)
                cut=threshold(y[tr[t]],pt,arch)
                pp=forecast(raw,arch,cal,params)
                dd=decision(pp,arch,cut)
                pred[name][j]=pp;dec[name][j]=dd
                rows.append(dict(key=name,outer=k,n_cal=sum(c),cal_Ibc=sum(y[tr[c]]==2),n_cut=sum(t),
                   cut_Ibc=sum(y[tr[t]]==2),cut=cut,no_calls=cut>1,params=json.dumps(params)))
                if k<0:models[name]=dict(params=params,cut=cut)
            assert np.array_equal(dec[name]>=0,valid[ids])
            assert np.isnan(pred[name][~valid[ids]]).all() and np.allclose(pred[name][valid[ids]].sum(1),1.)
            if arch=="flat" and cal in ("raw","temp"):
                i=names.index(old_key(fam,pop,view,cal="temperature" if cal=="temp" else "raw"))
                err=np.nanmax(abs(p0[i]-pred[name]))
                assert err<1.e-12 and np.array_equal(d0[i],dec[name]),(name,err)
                checks.append(dict(key=name,n=len(ids),max_diff=err))
            if arch=="hard":
                assert np.allclose(pred[name],pred[policy(fam,"soft",cal,pop,view)],equal_nan=True)
        print("Calibrated",tag(item),flush=True)
    assert (y[te]==-1).all()
    pd.DataFrame(rows).to_csv(R/"calibration.csv",index=False)
    pd.DataFrame(checks).to_csv(R/"controls.csv",index=False)
    (R/"models.json").write_text(json.dumps(models,indent=1,allow_nan=False))
    np.savez_compressed(R/"predictions.npz",ids=h.index[ids].to_numpy(str),keys=np.array(list(pred)),
            p=np.stack(list(pred.values())),d=np.stack(list(dec.values())))
    print(len(pred),"policies",len(checks),"matched frozen controls",flush=True)
if __name__=="__main__":nested()
