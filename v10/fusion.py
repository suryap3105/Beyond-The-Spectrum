"""Exploratory F0 transfer with the same date-screened roles and broader support."""
from dataclasses import replace
import numpy as np
import pandas as pd
import joblib
from benchmark import load, Data, ControlledRouted, CONTROL, calibration_for, infer
from study import opened, O, areas, get_controls, frame, CL
from models import assess, decisions, curve, cutoff
from v99_heads import Recipe

class Views(Data):
    def make(self,rec,idx,route,density=None):
        rec = replace(rec,regime=self.regime)
        v = super().make(rec,idx,route,density)
        if self.host is None:
            return v
        w = self.host[idx]
        if v.ndim==3:
            w = np.broadcast_to(w[:,None],(*v.shape[:2],w.shape[1]))
        return np.concatenate([v,w],axis=-1)

def go():
    h,x,y,roles,te = opened()
    tests = areas(h,te,y)
    ctrls = get_controls(h,te)
    data = load()
    tr,ca,th,sel = roles
    rows,records,selection = [],[],[]
    def save(arm,p,d,r):
        for key,mask in tests.items():
            met = assess(y[te][mask],p[mask],d[mask])
            for cc in (0,1):
                ix = mask & (d>=0) & ((y[te]==cc)|(y[te]==2))
                met[CL[cc]+"_boundary"] = curve(y[te][ix],p[ix,2]/p[ix][:,[2,cc]].sum(1))[0]
            rows.append(dict(arm=arm,subset=key,**met))
        records.append(frame(h,te,p,d,r).assign(arm=arm))
        print(arm,[(a["subset"],round(a["AP"],4),a["TP"],a["FP"]) for a in rows[-len(tests):3-len(tests)]],flush=True)
    p0,d0 = ctrls["F0"]
    for reg,extra in [("full",False),("full",True),("none",False),("none",True)]:
        print("Fitting posterior-integrated architecture",reg,extra,flush=True)
        H = data.h.copy()
        H["Q_D"] = h.ok_gr
        D = Views(H,data.bank,data.post,data.meta)
        D.cache = data.cache
        D.regime = reg
        D.host = x["host"] if extra else None
        block = dict(train=tr,cal=ca,threshold=th,test=sel,extra=np.empty(0,int))
        model = ControlledRouted().fit_arm(D,block,CONTROL)
        model.recipe = replace(model.recipe,regime=reg)
        for s in (0.,.5):
            key = "F0refit_"+reg+("_host" if extra else "")+f"_{s:.2f}"
            model.set_boundary(D,s)
            cal,cut = calibration_for(model,D,block)
            p,d,r = infer(model,D,te,cal,cut)
            p[d<0] = np.nan
            save(key,p,d,r)
            ps,ds,_ = infer(model,D,sel,cal,cut)
            ps[ds<0] = np.nan
            selection.append(dict(arm=key,**assess(y[sel],ps,ds)))
            if reg=="full" and not extra and s==0:
                # Explicitly exploratory after opening V10. Keep original F0 on its own support.
                m = d0>=0
                v,w = p.copy(),d.copy()
                v[m],w[m] = p0[m],d0[m]
                save("F0_with_extra_route",v,w,np.where(m,"legacy",r))
                j=th[~h.Q_D.to_numpy()[th] & h.redshift.gt(0).to_numpy()[th]]
                if (y[j]==2).any():
                    q,_,_ = infer(model,D,j,cal,cut)
                    sparse_cut = cutoff(y[j],q[:,2])
                    ww = decisions(v,sparse_cut)
                    ww[m] = d0[m]
                    save("F0_split_cut",v,ww,np.where(m,"legacy",r))
                    print("Sparse threshold support",len(j),sum(y[j]==2),sparse_cut,flush=True)
            if not s:
                joblib.dump(dict(model=model,cal=cal,cut=cut,regime=reg,host=extra),O/(key+".joblib"),compress=2)
    pd.DataFrame(rows).to_csv(O/"fusion.csv",index=False)
    pd.DataFrame(selection).to_csv(O/"fusion_selection.csv",index=False)
    pd.concat(records).to_csv(O/"fusion_scores.csv.gz",compression={"method":"gzip","mtime":0})

if __name__=="__main__":
    go()
