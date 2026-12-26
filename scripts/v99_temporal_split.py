"""Rolling origin splits. Blocks are defined using observation dates alone."""
import numpy as np
import pandas as pd
from v99_protocol import CL,csv

def schedule(h):
    development=h["sample"].eq("development")&h.truth.isin(CL)&h.available_mjd.le(60675)
    primary=development&h.Q_D&h.redshift.gt(0)
    dates=h.loc[primary,"available_mjd"].sort_values().to_numpy()
    def cutoff(q):return float(np.quantile(dates,np.clip(q,0,1),method="lower"))
    blocks=[]
    for i,t in enumerate([.44,.51,.58,.65,.72,.79,.86,.93,1.]):
        a,b,c=cutoff(t-.14),cutoff(t-.07),cutoff(t)
        end=cutoff(t+.07) if i<8 else np.inf
        def take(mask):return np.flatnonzero(mask.to_numpy())
        d=h.available_mjd
        roles=dict(train=take(primary&d.le(a)),cal=take(primary&d.gt(a)&d.le(b)),
                   threshold=take(primary&d.gt(b)&d.le(c)),test=take(primary&d.gt(c)&d.le(end)) if i<8 else np.array([],int))
        eligible_extra=h["sample"].isin(["acquired","expansion","supplement"])&h.truth.isin(CL)&h.redshift.gt(0)&d.le(a)
        base_groups=[set(h.iloc[idx].parent) for idx in roles.values()]
        if any(g&j for k,g in enumerate(base_groups) for j in base_groups[k+1:]):raise ValueError("Parent crosses roles")
        for key in ["train","cal","threshold"]:
            if set(h.iloc[roles[key]].truth)!=set(CL):raise ValueError("Unsupported chronological role")
        blocks.append(dict(fold=i,train_end=a,cal_end=b,threshold_end=c,test_end=end,extra=take(eligible_extra),**roles))
    return blocks

def available_inner(blocks,index):
    return [b["fold"] for b in blocks[:index] if b["test_end"]<=blocks[index]["train_end"]+1e-8]

def matched_extras(h,block,union=False):
    extra=h.iloc[block["extra"]]
    extra=extra[extra.Q_U if union else extra.Q_D]
    target=extra[extra.truth.eq("Ibc")|extra.subtype.isin(["SN IIb","SN Iax","SN Ia-91bg","SN Ia-pec"])]
    chosen=list(target.index);matches=[]
    cols=["redshift","peak_mag","peak_snr","n_g","n_r","pre_span","post_span"]
    for subtype in ["SN Ia","SN II"]:
        pool=extra[extra.subtype.eq(subtype)].copy()
        scale=h.iloc[block["train"]][cols].quantile(.75)-h.iloc[block["train"]][cols].quantile(.25)
        scale=scale.mask(scale<=0,1)
        for i,r in target[target.truth.eq("Ibc")].sort_index().iterrows():
            if pool.empty:break
            distance=((pool[cols]-r[cols].astype(float))/scale).fillna(2.).pow(2).sum(axis=1)
            j=distance.idxmin();chosen.append(j);matches.append(dict(fold=block["fold"],positive=i,control=j,subtype=subtype,distance=distance[j]))
            pool=pool.drop(j)
    return h.index.get_indexer(chosen),matches
