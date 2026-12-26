"""Fit paired ablations on fixed parent folds and save every calibration decision before evaluation."""
import argparse
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from v98_protocol import CACHE, ROOT, CL, FIVE, SEED, csv, jsonfile
from v98_heads import Head, calibrate, apply_calibration
from v98_split import split
from v98_frontier import choose

# arm, physical data, head, eligibility for calibration-only candidate selection
ARMS={
    "A_detect":("A","point",True),"B_forced":("B","point",False),"C_union":("C","point",True),
    "D_forced_draws":("B","propagate",False),"union_draws":("C","propagate",True),
    "hierarchy":("C","hierarchy",True),"minority":("C","minority",True),"ranking":("C","rank",True),
    "expanded":("C","expanded",True),"encoder":("E","point",False),"encoder_physics":("CE","fusion",True),
    "SP_R2_median":("S","point",False),"SP_R3":("S","sp_natural",False),"SP_R4":("S","sp_balanced",False),"SP_R5_R6":("S","sp_published",False),
    "SP_R7":("A","phase_sp",True),"SP_R8":("AS","fusion_sp",True),
    "host_physics":("AH","point",False),"legacy_matched":("L","point",True),
    "revised_and_legacy":("CL","minority",True),"neural_ce":("C","neural_ce",True),
    "logit_adjusted":("C","logit_adjusted",True),"contrastive":("C","contrastive",True),
    "extended_shape":("CX","minority",True)
}
CHECK=ROOT/"checkpoints"
PRED=ROOT/"sealed_forecasts"


@lru_cache(1)
def parents():return pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")


@lru_cache(3)
def physical(arm,view):
    with np.load(CACHE/"bank"/f"{arm}_{view}.npz") as f:
        if not np.array_equal(f["ids"],parents().index.to_numpy(str)):raise ValueError("Feature roster changed")
        if arm in ("B","C"):
            from v98_protocol import sha
            if "source_sha" not in f or str(f["source_sha"])!=sha(CACHE/"forced_curves.joblib"):
                raise ValueError("Rebuild the forced feature bank from the current quality-controlled visits")
        return f["features"],f["coverage"]


def sp_features(samples,maximum,z):
    from astropy.cosmology import Planck13
    if z is None:return np.delete(samples,[0,3],axis=1)
    if not np.isfinite(z) or z<=0:return np.full((len(samples),15),np.nan)
    mag=-2.5*np.log10(maximum)+26.3-Planck13.distmod(z).value+2.5*np.log10(1+z)
    return np.column_stack([np.delete(samples,3,axis=1),np.full(len(samples),z),np.full(len(samples),mag)])


@lru_cache(2)
def sp_matrix(regime):
    from v98_protocol import sha
    inventory=ROOT/"baseline_reproduction/posterior_inventory.csv.gz"
    if not inventory.exists():
        raise ValueError("Audit completed posterior refits before training")
    cache=CACHE/"bank"/f"S_{regime}.npz"
    fingerprint=sha(inventory)
    if cache.exists():
        with np.load(cache) as data:
            if str(data["source_sha"])==fingerprint:return data["features"]
    h=parents()
    out=np.full((len(h),129,15 if regime=="full" else 12),np.nan,dtype=np.float32)
    for j,(oid,row) in enumerate(h.iterrows()):
        path=CACHE/"posteriors"/(oid+".npz")
        if not path.exists():continue
        with np.load(path) as data:
            if data["median_chisq"]>1.2:continue
            samples=data["draws"]
            chosen=np.concatenate([np.median(samples,axis=0,keepdims=True),samples[np.arange(128)%len(samples)]])
            out[j]=sp_features(chosen,float(data["max_flux"]),row.redshift if regime=="full" else None)
    tmp=cache.with_suffix(".partial")
    with tmp.open("wb") as file:np.savez_compressed(file,features=out,source_sha=fingerprint)
    tmp.replace(cache)
    return out


@lru_cache(1)
def native_curves():return joblib.load(CACHE/"curves.joblib")


@lru_cache(2)
def legacy(view):return pd.read_pickle(CACHE/"bank"/("legacy_"+view+".pkl.gz"))


@lru_cache(2)
def embeddings(regime,fold,view):
    import torch
    from v98_encoder import Encoder,encode,tokens
    from v98_features import view as make_view
    torch.set_num_threads(2)
    path=CACHE/"encoder"/f"{regime}_{fold}.pt"
    checkpoint=torch.load(path,weights_only=True,map_location="cpu")
    encoder=Encoder()
    encoder.load_state_dict(checkpoint["state"]);encoder.eval()
    curves=native_curves()
    seq=[make_view(curves[k]["full"],curves[k]["early"],view) for k in parents().index]
    v=encode(encoder,[tokens(a) for a in seq])
    v[[not len(a) for a in seq]]=np.nan
    return v


def design(name,regime,fold,ids,view=None):
    rep=ARMS[name][0]
    view=view or regime
    ix=parents().index.get_indexer(ids)
    if np.min(ix)<0:raise ValueError("Unrecognized parent")
    blocks=[]
    if rep[0] in "ABC":
        arm=rep[0] if view in ("full","unknown_z") else "A"
        blocks.append(physical(arm,view)[0][ix])
        if "X" in rep:
            from v98_shape import add_shape
            blocks[0]=add_shape(blocks[0])
    if "S" in rep:
        sp=sp_matrix(regime)[ix]
        if blocks:sp=sp[:,:blocks[0].shape[1]]
        blocks.append(sp if view in ("full","unknown_z") else np.full_like(sp,np.nan))
    if "E" in rep:
        e=embeddings(regime,fold,view)[ix,None,:]
        blocks.append(np.repeat(e,12,axis=1) if blocks else e)
    if "H" in rep:
        table=pd.read_csv(ROOT/"acquisition/host_associations.csv.gz").set_index("oid").reindex(ids)
        vals=table[["g_r","r_i","r","offset_radii"]].to_numpy(float)
        known=table.accepted.eq(True).to_numpy() & np.array([len(native_curves()[i]["full"])>0 and native_curves()[i]["full"][0,0]>=58850 for i in ids])
        vals[~known]=np.nan
        blocks.append(np.repeat(vals[:,None,:],12,axis=1))
    if "L" in rep:
        vals=legacy(view).loc[ids].to_numpy()[:,None,:]
        blocks.append(np.repeat(vals,12,axis=1) if blocks else vals)
    return np.concatenate(blocks,axis=2) if len(blocks)>1 else blocks[0]


def decision(p,threshold,classes,supported):
    names=np.asarray(classes)
    alternative=p.copy()
    k=classes.index("Ibc")
    alternative[:,k]=-1.
    d=np.where(p[:,k]>=threshold,"Ibc",names[alternative.argmax(1)])
    return np.where(supported,d,"abstain")


def records(h,ids,p,supported,raw,temp,threshold,classes):
    table=h.loc[ids,["parent","sample","truth","five","eligible","redshift","subtype"]].copy()
    for j,c in enumerate(classes):table[c]=p[:,j];table["raw_"+c]=raw[:,j]
    table["decision"]=decision(p,threshold,classes,supported)
    table["argmax"]=np.where(supported,np.asarray(classes)[p.argmax(1)],"abstain")
    table["support"]=supported;table["temperature"]=temp;table["threshold"]=threshold
    return table.reset_index()


def forecast(checkpoint,regime,fold,ids,view=None):
    h=parents();name=checkpoint["name"];classes=checkpoint["classes"]
    x=design(name,regime,fold,ids,view)
    raw,supported=checkpoint["head"].predict(x)
    p=apply_calibration(raw,checkpoint["temperature"])
    p[~supported]=checkpoint["head"].prior
    return records(h,ids,p,supported,raw,checkpoint["temperature"],checkpoint["threshold"],classes)


def fit(name,regime,fold,task):
    h=parents()
    classes,target=(CL,"truth") if task=="three" else (FIVE,"five")
    base,cal,test=split(h,regime,fold,classes,target)
    rep,mode,_=ARMS[name]
    train=base.copy()
    if mode=="expanded":
        eligible=pd.read_csv(ROOT/"acquisition/coverage.csv.gz").set_index("object_id").C_qualified.reindex(h.index)
        take=h["sample"].isin(["supplement","expansion"])&h.truth.isin(classes)&eligible
        if regime=="full":take&=h.redshift.gt(0)
        train+=list(h.index[take])
    if set(h.loc[train,"parent"])&set(h.loc[cal+test,"parent"]):raise ValueError("Training identity leakage")
    x=design(name,regime,fold,train)
    y=h.loc[train,target].map(classes.index).to_numpy()
    avail=np.isfinite(x).any(axis=(1,2))
    keep=avail if "S" in rep and rep=="S" else np.ones(len(train),dtype=bool)
    if len(np.unique(y[keep]))!=len(classes):
        # A fold can have no signed forced measurements for a historical rare family.
        keep[:]=True
    train=list(np.asarray(train)[keep]);y=y[keep];x=x[keep]
    ix=h.index.get_indexer(train)
    matching=np.column_stack([h.loc[train,"redshift"].values if regime=="full" else np.zeros(len(train)),
                              np.log1p(physical("A",regime)[1][ix][:,[0,2,3]].clip(0))])
    if mode in ("neural_ce","logit_adjusted","contrastive"):
        from v98_objectives import ObjectiveHead
        head=ObjectiveHead().fit(x,y,mode,classes,matching)
    else:head=Head().fit(x,y,mode,classes,matching)
    raw,supported=head.predict(design(name,regime,fold,cal))
    truth=h.loc[cal,target].map(classes.index).to_numpy()
    temp=calibrate(raw[supported],truth[supported]) if supported.any() else 1.
    p=apply_calibration(raw,temp);p[~supported]=head.prior
    k=classes.index("Ibc")
    pos=truth==k
    threshold=choose(pos,p[:,k],supported)
    out=dict(head=head,name=name,classes=classes,task=task,regime=regime,fold=fold,train=train,calibration=cal,
             test=test,temperature=temp,threshold=threshold,cal_AP=average_precision_score(pos,p[:,k]),
             cal_loss=-np.log(p[np.arange(len(p)),truth].clip(1e-12)).mean())
    if "L" in rep:out["legacy_columns"]=list(legacy(regime).columns)
    return out,records(h,cal,p,supported,raw,temp,threshold,classes)


def run(group,available_only=False,regimes=("full","unknown_z"),tasks=("three","five")):
    CHECK.mkdir(parents=True,exist_ok=True);PRED.mkdir(parents=True,exist_ok=True)
    for regime in regimes:
        for task in tasks:
            for fold in [*range(10),-1]:
                for name,(rep,mode,_) in ARMS.items():
                    if task=="five" and name not in ("A_detect","SP_R5_R6","SP_R8"):continue
                    category="legacy" if "L" in rep else "host" if "H" in rep else "sp" if "S" in rep else "ssl" if "E" in rep else "base" if rep=="A" else "forced"
                    if mode in ("neural_ce","logit_adjusted","contrastive") or "X" in rep:category="objectives"
                    if group!=category:continue
                    if available_only and category=="ssl" and not (CACHE/"encoder"/f"{regime}_{fold}.pt").exists():continue
                    key=f"{task}_{regime}_{fold}_{name}"
                    path=CHECK/(key+".joblib");pred=PRED/(key+".csv.gz")
                    if pred.exists() and path.exists() and (ROOT/"calibration"/pred.name).exists():continue
                    checkpoint,cal=fit(name,regime,fold,task)
                    csv(cal,"calibration/"+key+".csv.gz")
                    tmp=path.with_suffix(".partial");joblib.dump(checkpoint,tmp,compress=2);tmp.replace(path)
                    table=forecast(checkpoint,regime,fold,checkpoint["test"])
                    csv(table,"sealed_forecasts/"+pred.name)
                print(group,task,regime,fold,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=["base","sp","ssl","forced","host","legacy","objectives"])
    parser.add_argument("--regime",choices=["full","unknown_z"],nargs="+",default=["full","unknown_z"])
    parser.add_argument("--task",choices=["three","five"],nargs="+",default=["three","five"])
    parser.add_argument("--available-only",action="store_true")
    options=parser.parse_args()
    run(options.group,options.available_only,options.regime,options.task)
