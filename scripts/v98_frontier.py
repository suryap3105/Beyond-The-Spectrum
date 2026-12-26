"""Empirical operating curves, including ties and the no-call endpoint."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from v98_protocol import CL, FIVE, OLD, PRIOR, ROOT, csv


def frontier(truth, scores):
    truth = np.asarray(truth, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all() or truth.all() or not truth.any():
        raise ValueError("The frontier needs finite scores and both classes")
    order = np.argsort(-scores, kind="stable")
    values = scores[order]
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]),len(values)-1]
    tp = np.r_[0,np.cumsum(truth[order])[ends]]
    fp = np.r_[0,ends+1-tp[1:]]
    recall, fpr = tp / truth.sum(), fp / (~truth).sum()
    with np.errstate(invalid="ignore",divide="ignore"):
        std = PRIOR*recall/(PRIOR*recall+(1-PRIOR)*fpr)
        precision = tp/(tp+fp)
    return pd.DataFrame(dict(threshold=np.r_[np.nextafter(values[0],np.inf),values[ends]],TP=tp,FP=fp,
                             FN=truth.sum()-tp,TN=(~truth).sum()-fp,recall=recall,FPR=fpr,
                             precision=precision,precision_083=std))


def choose(y,scores,supported=None):
    # Unsupported parents remain in the class denominators and never receive a call.
    values=np.asarray(scores) if supported is None else np.where(supported,scores,-1.)
    tab = frontier(y,values)
    candidates = tab[(tab.threshold>=0)&(tab.FPR<=.02)&(tab.precision_083>=.70)]
    if candidates.empty:return float(np.nextafter(1.,np.inf))
    return float(candidates.sort_values(["recall","FPR","threshold"],ascending=[False,True,False]).iloc[0].threshold)


def run():
    from v97_ztf_score import stats,release_files
    summary, tables, reproduced = [], [], []
    for view,release,_ in release_files():
        published = pd.read_csv(release).set_index("Name")
        for task,classes,truth in [("three",CL,"truth"),("five",FIVE,"five")]:
            frames = [pd.read_csv(OLD/f"pred_{task}_{view}_{i}.csv.gz").query("view==@view and eligible") for i in range(10)]
            rows = pd.concat(frames)
            if view=="full": rows=rows[rows.redshift.gt(0)]
            for name,g in rows.groupby("model"):
                if name not in ("PHASE","Superphot+","Avocado","ParSNIP"):continue
                y = g[truth].map(classes.index).values
                reproduced.append(dict(task=task,view=view,model=name,**stats(y,g[classes].values,classes,g.decision)))
            base = rows[rows.model.eq("PHASE")].copy()
            match = published.loc[base.object_id]
            if not np.array_equal(match.Fold.values,base.fold.values):raise ValueError("Mismatched folds")
            p = match[["pSNIa","pSNII","pSNIIn","pSLSNI","pSNIbc"]].to_numpy()
            if task=="three":
                p=np.column_stack([p[:,0],p[:,1]+p[:,2],p[:,4]])
                p=p/p.sum(1,keepdims=True)
            reproduced.append(dict(task=task,view=view,model="published_Superphot+",**stats(base[truth].map(classes.index),p,classes)))
            if task!="three":continue
            scores = {"PHASE natural":base.Ibc,"PHASE equal prior":base.equal_Ibc,
                      "released Superphot+":p[:,-1]}
            # Prior odds are indexed by the actual historical outer-training population.
            train = base.groupby("fold").truth.value_counts().unstack(fill_value=0)
            prior = (train.sum()-train).div((train.sum()-train).sum(axis=1),axis=0)
            for weight in [.25,.5,.75]:
                adjusted = base[CL].values / prior.loc[base.fold,CL].values**weight
                scores[f"PHASE prior exponent {weight}"] = (adjusted/adjusted.sum(1,keepdims=True))[:,-1]
            for name,values in scores.items():
                tab=frontier(base.truth.eq("Ibc"),values)
                tables.append(tab.assign(view=view,model=name))
                for cap in [.01,.02,.083*.6*(1-.7)/(.7*.917),.04]:
                    row=tab[tab.FPR<=cap].sort_values(["TP","FP"],ascending=[False,True]).iloc[0]
                    summary.append(dict(view=view,model=name,FPR_cap=cap,AP=average_precision_score(base.truth.eq("Ibc"),values),
                                        joint_60_70=bool(((tab.recall>=.6)&(tab.precision_083>=.7)).any()),**row.to_dict()))
    metrics=pd.DataFrame(reproduced)
    archived=pd.read_csv(OLD/"metrics.csv").query("sample=='development' and cohort=='qualified'")
    checked=metrics.merge(archived,on=["task","view","model"],suffixes=("","_frozen"),validate="one_to_one")
    for key in ["AP","TP","FP","recall","macro_F1","log_loss","balanced_loss"]:
        if not np.allclose(checked[key],checked[key+"_frozen"],atol=1e-10):raise ValueError("Frozen metric mismatch "+key)
    csv(metrics,"baseline_reproduction/metrics.csv")
    csv(pd.DataFrame(summary),"threshold_frontiers/operating_points.csv")
    csv(pd.concat(tables),"threshold_frontiers/all_thresholds.csv.gz")


if __name__ == "__main__":
    run()
