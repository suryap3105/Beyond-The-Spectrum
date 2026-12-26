"""Physical-parent split shared by every model and representation."""
import numpy as np
from sklearn.model_selection import train_test_split
from v98_protocol import CL, SEED


def split(h,regime,fold,classes=CL,target="truth"):
    historical=h["sample"].eq("development") & h[target].isin(classes)
    outer=h.published_fold_z.fillna(h.fold) if regime=="full" else h.fold
    qualified=h.eligible & (h.redshift.gt(0) if regime=="full" else True)
    fit=h[historical&qualified&outer.ne(fold)]
    train,cal=train_test_split(fit.index,test_size=.20,random_state=SEED,stratify=fit[target])
    test=h.index[h["sample"].eq("future") if fold==-1 else historical&outer.eq(fold)]
    groups=[set(h.loc[idx,"parent"]) for idx in (train,cal,test)]
    if any(groups[i]&groups[j] for i,j in [(0,1),(1,2),(0,2)]):raise ValueError("Cross-fold physical parent")
    return list(train),list(cal),list(test)
