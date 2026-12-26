"""Disjoint physical parents within an auxiliary, nuclear-selected panel. No transfer to main fits."""
from base import *
from probes import fit,matrix
from score import estimate
from astropy.cosmology import Planck13
from sklearn.model_selection import StratifiedKFold

def run():
    n=pd.read_csv(V/"features/nuclear.csv",index_col=0)
    a=pd.read_csv(V/"features/cohort.csv",index_col=0)
    b=pd.read_csv(S/"bts_screen.csv",index_col=0).query("not ambiguous")
    gate=a[a["sample"].eq("future")].copy()
    gate["aliases"]=gate.index+"|"+gate.parent
    old=pd.read_csv(S/"v97.csv",index_col=0).query("sample=='temporal'").copy()
    old["aliases"]=old.index+"|"+old.parent.fillna("")+"|"+old.IAUID.fillna("")
    banned=veto(n,gate)|veto(n,old)
    with np.load(V/"features/nuclear.npz") as raw:
        assert np.array_equal(n.index,raw["ids"])
        x={k:raw[k] for k in raw.files if k!="ids"}
    host=pd.read_csv(V/"inputs/host_associations.csv.gz",index_col="oid").reindex(n.index)
    a=a.reindex(n.index)
    b=b.reindex(n.index)
    za=a.redshift.where(np.linalg.norm(sky(a)-sky(n),axis=1)<=LIMIT)
    zb=b.redshift.where(np.linalg.norm(sky(b)-sky(n),axis=1)<=LIMIT)
    z=za.fillna(zb)
    z=z.where(z.gt(0)&(za.isna()|zb.isna()|((za-zb).abs()<.005)))
    accepted=host.accepted.eq(True)&host.g_r.notna()&host.r_i.notna()&a.parent.notna()
    x["host"]=host[["g_r","r_i"]].where(accepted).to_numpy("f4")
    dm=np.full(len(z),np.nan)
    dm[z.notna()]=Planck13.distmod(z[z.notna()].to_numpy()).value
    # Flux is microjansky. Compute an absolute AB peak proxy without an object-specific K correction.
    peaks=x["force"][:,[NAMES.index(k+"_log_peak") for k in "gr"]]
    x["distance"]=np.column_stack([z,23.9-2.5*peaks-dm[:,None]])
    # Radius and offset are observed catalog quantities unrelated to any fitted light curve.
    x["environment"]=host[["radius","offset_radii","r"]].where(accepted).to_numpy("f4")
    x["environment"][:,2]-=dm
    good=n.included & n.ok_force & ~banned
    labels=n.truth.map(codes).to_numpy(int)
    common=good&n.ok_bright&n.ok_thin&n.ok_i&accepted&z.notna()&np.isfinite(x["environment"]).all(axis=1)
    if n.loc[good,"parent"].duplicated().any():raise ValueError("Duplicate parent")
    panel=n[["parent","truth","subtype","ok_i","ok_bright","ok_force","ok_thin"]].copy()
    panel["redshift"]=z
    panel["host"]=accepted
    panel["banned"]=banned
    panel["admitted"]=good
    panel["complete"]=common
    panel.to_csv(R/"nuclear_roster.csv")
    idx=np.flatnonzero(good)
    split=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(idx,labels[idx]))
    # First and last steps refer to different measured data; each transition uses precisely the same held parents.
    variants=["thin","force","force+distance","force+distance+i","force+distance+i+host",
              "force+distance+i+host+environment","bright","force+i"]
    rows,changes,results=[],[],[]
    for kind in ("lgb","extra"):
        pred={}
        for view in variants:
            p=np.full((len(n),3),np.nan)
            role=np.full(len(n),-1)
            aa=matrix(x,view)
            for k,(tr,va) in enumerate(split):
                t,j=idx[tr],idx[va]
                if view=="bright":t=t[n.ok_bright.to_numpy()[t]]
                if view=="thin":t=t[n.ok_thin.to_numpy()[t]]
                assert not set(n.parent.iloc[t])&set(n.parent.iloc[j])
                m=fit(aa,labels,t,t,kind,SEED+k)
                p[j]=m.predict_proba(aa[j])
                role[j]=k
            if not np.isfinite(p[idx]).all():raise ValueError("Missing OOF")
            pred[view]=p[:,2]
            results.append(pd.DataFrame(dict(object_id=n.index[idx],learner=kind,view=view,fold=role[idx],
                          truth=labels[idx],p_Ibc=p[idx,2])))
            for group,g in [("complete",common),("paired_i",good&n.ok_i),("paired_bright",good&n.ok_bright),("paired_thin",good&n.ok_thin)]:
                if view=="thin" and group not in ("paired_thin","complete"):continue
                if view=="bright" and group not in ("paired_bright","complete"):continue
                ix=np.flatnonzero(g)
                m=curve(labels[ix],p[ix,2])
                rows.append(dict(learner=kind,group=group,feature=view,n=len(ix),Ibc=sum(labels[ix]==2),AP=m[0],partial=m[1],low=m[2]))
        for before,after,mask,group in ([(u,v,common,"complete") for u,v in zip(variants[:5],variants[1:6])]
                +[("force","force+i",good&n.ok_i,"paired_i"),("bright","force",good&n.ok_bright,"paired_bright"),
                  ("thin","force",good&n.ok_thin,"paired_thin")]):
            j=np.flatnonzero(mask)
            for d in estimate(labels[j],pred[before][j],pred[after][j],500):
                changes.append(dict(learner=kind,group=group,before=before,after=after,n=len(j),Ibc=sum(labels[j]==2),**d))
        print("Completed",kind,"external",len(idx),"complete",int(sum(common)),flush=True)
    t=pd.DataFrame(rows)
    t.to_csv(R/"nuclear.csv",index=False)
    pd.DataFrame(changes).to_csv(R/"nuclear_paired.csv",index=False)
    pd.concat(results).to_csv(R/"nuclear_oof.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(t.query("group=='complete'").round(4).to_string(index=False))

if __name__=="__main__":run()
