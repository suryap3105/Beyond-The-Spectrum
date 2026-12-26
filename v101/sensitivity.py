"""Exploratory checks motivated by the primary audit. No model selection."""
from base import *
from probes import train,folds,matrix
from score import inputs,groups,estimate
from scipy.optimize import linear_sum_assignment
from astropy.cosmology import Planck13

def matched(h):
    # Use only training data. Each new positive gets one existing Ia and II control without replacement.
    cols=["redshift","peak_mag","peak_snr","night_count","pre_span","post_span","gr_balance"]
    a=h[cols].to_numpy(float)
    a[:,2:6]=np.log1p(np.maximum(a[:,2:6],0))
    s=a[h.original]
    a=np.where(np.isfinite(a),a,np.nanmedian(s,axis=0))
    a=(a-np.nanmean(s,axis=0))/np.nanstd(s,axis=0)
    rows=[]
    weights=np.ones(len(h))
    for flag in [False,True]:
        j=np.flatnonzero(h.new_dated&h.truth.eq("Ibc")&h.prior_support.eq(flag))
        for cl in ["Ia","II"]:
            controls=np.flatnonzero(h.original&h.truth.eq(cl)&h.prior_support.eq(flag))
            dist=np.linalg.norm(a[j,None,:]-a[controls][None,:,:],axis=2)
            p,q=linear_sum_assignment(dist)
            if len(p)!=len(j): raise ValueError("Not enough controls")
            weights[controls[q]]+=1
            for u,v in zip(p,q):
                rows.append(dict(case=h.index[j[u]],control=h.index[controls[v]],type=cl,
                                 old=flag,distance=dist[u,v]))
    pairs=pd.DataFrame(rows)
    assert pairs.control.is_unique
    pairs.to_csv(R/"matches.csv",index=False)
    return weights

def score():
    h,x,y,te=dataset()
    tr=np.flatnonzero(h.dated)
    original=np.flatnonzero(h.original)
    flavor=np.select([h.original,h.new_dated],[0,1],default=2)
    old=h.prior_support.to_numpy()
    f=folds(y,np.flatnonzero(h.archival),old,flavor)
    weights=np.ones(len(h))
    for t in range(3):
        for r in [True,False]:
            mask=(y==t)&(old==r)
            weights[mask]=sum(mask[original])/sum(mask[tr])
    similar=matched(h)
    both=(h.ok_gr&h.ok_force&h.ok_union).to_numpy()
    # Paired flux experiments obtain luminosities from their own observed peaks.
    z=h.redshift.to_numpy(float)
    dm=np.full(len(y),np.nan)
    dm[z>0]=Planck13.distmod(z[z>0]).value
    for k in ["union","gr","force"]:
        pos=[NAMES.index(b+"_log_peak") for b in "gr"]
        log_flux=x[k][:,pos]
        x[k+"_lum"]=np.column_stack([27.5-2.5*log_flux-dm[:,None],z])
    grid=[
      ("preserve_cells","gr+z",tr,original,weights),
      ("matched_control_weight","gr+z",tr,original,similar),
      ("old_detections","gr+gr_lum",original,original,None),
      ("old_signed","union+union_lum",original,original,None),
      ("cell_detections","gr+gr_lum",tr,original,weights),
      ("cell_signed","union+union_lum",tr,original,weights),
      ("detections","gr+gr_lum",tr,original,None),
      ("signed_union","union+union_lum",tr,original,None),
      ("signed_union_host","union+union_lum+host",tr,original,None)]
    sub=tr[both[tr]]
    for k in ["gr","union","force"]:
        grid.append(("paired_"+k,k+"+"+k+"_lum",sub,sub,None))
    results,pred,support=[],{},[]
    for kind in ["lgb","extra"]:
        for key,features,t,b,w in grid:
            a=matrix(x,features)
            m,temp,cut,oof=train(a,y,t,b,f,kind,importance=w)
            j=both[te] if key.startswith(("paired_","signed_")) or key in ("cell_signed","old_signed") else h.ok_gr.to_numpy()[te]
            p=np.full((len(te),3),np.nan)
            p[j]=calibrated(m.predict_proba(a[te[j]]),temp)
            d=decisions(p,cut)
            arm=kind+"__"+key
            pred[arm]=p,d
            results.append(pd.DataFrame(p,columns=CL).assign(object_id=h.index[te],key=arm,decision=d))
            support.append(dict(key=arm,train=len(t),Ibc=sum(y[t]==2),extra=sum(~old[t]),
                        extra_Ibc=sum(~old[t]&(y[t]==2)),cut=cut,temperature=temp))
            print(arm,flush=True)
    pd.DataFrame(support).to_csv(R/"sensitivity_fit.csv",index=False)
    pd.concat(results).to_csv(R/"sensitivity_forecast.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    h,y,te,primary=inputs()
    pred.update(primary)
    slices=groups(h,y,te)
    rows=[]
    for kind in ["lgb","extra"]:
        for before,after in [("old_detections","old_signed"),("cell_detections","cell_signed"),
             ("old_signed","cell_signed"),("old_detections","cell_signed"),("signed_union","cell_signed"),
             ("original__gr+z","preserve_cells"),("dated__gr+z","preserve_cells"),("dated__gr+z","matched_control_weight"),
             ("detections","signed_union"),("signed_union","signed_union_host"),
             ("paired_gr","paired_union"),("paired_gr","paired_force")]:
            a,d=pred[kind+"__"+before]
            b,e=pred[kind+"__"+after]
            for g in ("usable","extra","matched","extra_2026"):
                j=slices[g]&(d>=0)&(e>=0)
                if after=="signed_union_host":j&=h.has_host.to_numpy()[te]
                t=y[te][j]
                left,right=curve(t,a[j,2]),curve(t,b[j,2])
                for k,v in enumerate(estimate(t,a[j,2],b[j,2],500)):
                    rows.append(dict(learner=kind,control=before,variant=after,group=g,n=sum(j),Ibc=sum(t==2),
                              before=left[k],after=right[k],**v))
    tab=pd.DataFrame(rows)
    tab.to_csv(R/"sensitivity.csv",index=False)
    print(tab.query("group=='extra' and metric=='AP'")[["learner","variant","Ibc","before","after","delta","lower","upper"]].round(4).to_string(index=False))

if __name__=="__main__":score()
