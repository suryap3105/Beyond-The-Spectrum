"""Equal-prior native-band evidence and parent-matched development comparisons."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v96_census import OUT, PS1, ZIP

CL = ["Ia","II","Ibc"]
GROUPS = ["brightness","colour","temporal","decline","morphology"]
LATENT = ["color","color_error","s1","s1_error","s2","s2_error","s3","s3_error",
          "luminosity","luminosity_error","reference_time_error"]
TRIALS = {"A":"P","B":"G","C":"S","D":"L","E":"PG","F":"PS","G":"GS","H":"PGS","I":"PGSL"}


def prior(y):
    counts = np.bincount(y,minlength=3)
    if np.any(counts==0):
        raise ValueError("All three families must have training support")
    return counts/counts.sum()


def adjust(q, proportions):
    p = q*np.asarray(proportions)
    return p/p.sum(axis=1,keepdims=True)


def tree(x,y,balanced=True):
    label,n = np.unique(y,return_counts=True)
    weight = pd.Series(len(y)/(len(n)*n),index=label).loc[y].values if balanced else None
    return HistGradientBoostingClassifier(max_iter=80,learning_rate=.06,max_leaf_nodes=7,
            min_samples_leaf=8,l2_regularization=2.,early_stopping=False,random_state=96).fit(
                x,y,sample_weight=weight)


class Measurements:
    def __init__(self, table):
        if table.duplicated(["object_id","feature"]).any():
            raise ValueError("Repeated feature record")
        have = table.state.isin(["present","absent"])
        if (table.loc[~have,["value","sigma"]].notna().any().any()
                or not np.isfinite(table.loc[have,["value","sigma"]]).all().all()
                or table.loc[have,"sigma"].lt(0).any()):
            raise ValueError("Inconsistent feature support")
        self.values = table.pivot(index="object_id",columns="feature",values="value")
        self.errors = table.pivot(index="object_id",columns="feature",values="sigma")[self.values.columns]
        self.groups = table.drop_duplicates("feature").set_index("feature").loc[self.values.columns,"group"].to_numpy()
        self.features = list(self.values)


class Evidence:
    """Gaussian measurement-error approximation, with exact neutral factors for missing data."""
    def __init__(self, x, sigma, y, groups):
        self.groups = groups
        self.mean = np.zeros((3,x.shape[1]))
        self.variance = np.ones_like(self.mean)
        self.eligible = np.zeros_like(self.mean,dtype=bool)
        for j in range(x.shape[1]):
            obs = np.isfinite(x[:,j])
            if obs.sum()<6:
                continue
            scale = np.std(x[obs,j])
            if scale<1e-8:
                continue
            for k in range(3):
                use = obs & (y==k)
                n = use.sum()
                if n<3:
                    continue
                s2 = np.maximum(scale**2*.05,np.var(x[use,j])-np.mean(sigma[use,j]**2))
                self.variance[k,j] = (n*s2+5*scale**2)/(n+5)
                weights = 1/(self.variance[k,j]+sigma[use,j]**2)
                self.mean[k,j] = np.average(x[use,j],weights=weights)
                self.eligible[k,j] = True

    def factors(self,x,sigma,classes=(0,1,2)):
        eligible = self.eligible[list(classes)].all(axis=0)
        present = np.isfinite(x) & eligible[None,:]
        s2 = self.variance[None,:,:]+sigma[:,None,:]**2
        logpdf = -.5*(np.log(s2)+(x[:,None,:]-self.mean[None,:,:])**2/s2)
        logpdf -= logpdf[:,classes,:].mean(axis=1,keepdims=True)
        logpdf = np.where(present[:,None,:],np.clip(logpdf,-3,3),0.)
        factors, n = [], []
        for group in GROUPS:
            take = self.groups==group
            count = present[:,take].sum(axis=1)
            factors.append(logpdf[:,:,take].sum(axis=2)/np.maximum(1,count[:,None]))
            n.append(count)
        return np.stack(factors,axis=-1),np.stack(n,axis=-1)


class PhysicalHead:
    """Learn three pair boundaries from training-only cross-fitted physical evidence."""
    def __init__(self, x, sigma, y, groups):
        self.evidence = Evidence(x,sigma,y,groups)
        self.pairs = {}
        for a,b in combinations(range(3),2):
            use = np.flatnonzero((y==a)|(y==b))
            splits = min(3,min(np.bincount((y[use]==b).astype(int))))
            if splits<2:
                raise ValueError("Insufficient parents for pair training")
            design = np.empty((len(use),len(GROUPS)))
            for tr,te in StratifiedKFold(splits,shuffle=True,random_state=961).split(use,y[use]):
                train,valid = use[tr],use[te]
                fit = Evidence(x[train],sigma[train],y[train],groups)
                f,_ = fit.factors(x[valid],sigma[valid],(a,b))
                design[te] = f[:,b]-f[:,a]
            self.pairs[a,b] = LogisticRegression(class_weight="balanced",C=.2,fit_intercept=False,
                                                 max_iter=500).fit(design,y[use])

    def predict(self,x,sigma):
        f,n = self.evidence.factors(x,sigma)
        p = {g:softmax(f[:,:,j],axis=1) for j,g in enumerate(GROUPS)}
        p["physical"] = softmax(f.sum(axis=2),axis=1)
        coupled = np.zeros((len(x),3))
        traces = {}
        for (a,b),fit in self.pairs.items():
            pair,count = self.evidence.factors(x,sigma,(a,b))
            odds = fit.decision_function(pair[:,b]-pair[:,a])
            coupled[:,a] -= odds/3
            coupled[:,b] += odds/3
            traces[CL[b]+"/"+CL[a]] = (odds,count.sum(axis=1))
        p["pair_physics"] = softmax(coupled,axis=1)
        return p,n,traces


def record(h,q,train_prior,model,fold,view="full"):
    if np.shape(q)!=(len(h),3) or not np.isfinite(q).all() or not np.allclose(q.sum(1),1):
        raise ValueError(model)
    return pd.DataFrame(adjust(q,train_prior),index=h.index,columns=CL).join(
        pd.DataFrame(q,index=h.index,columns=["equal_"+c for c in CL])).join(
        h[["parent","survey","role","truth","subtype"]]).assign(model=model,fold=fold,view=view)


def physical_record(h,q,train_prior,model,fold,view,counts,pairs):
    result = record(h,q,train_prior,model,fold,view)
    if model in GROUPS:
        n = counts[:,GROUPS.index(model)]
    elif model=="pair_physics":
        n = np.maximum.reduce([v[1] for v in pairs.values()])
    else:
        n = counts.sum(axis=1)
    result["evidence_status"] = np.where(n>0,"supported","unresolved")
    result["specialist_decision"] = np.where(n>0,result[CL].idxmax(axis=1),"abstain")
    if (n==0).any() and not np.allclose(q[n==0],1/3):
        raise ValueError("Unsupported feature affected the evidence odds")
    return result


def write_frames(rows,name):
    pd.concat(rows).to_csv(OUT/name,index_label="object_id",compression=ZIP)


def inputs():
    h = pd.read_csv(PS1/"PS1_hosts.csv",index_col="object_id")
    records = pd.read_csv(OUT/"identity_records.csv.gz")
    meta = records[records.source.eq((PS1/"PS1_hosts.csv").as_posix())].set_index("object_id")
    h["parent"] = meta.loc[h.index,"parent"]
    parents = pd.read_csv(OUT/"parents.csv.gz").set_index("parent")
    pa = parents.loc[h.parent]
    legacy_hold = pa.roles.map(lambda s:"YSE evaluation" in s.split("|") or "historical reserves and controls" in s.split("|"))
    h["eligible"] = (pa.conflict.isna() & ~legacy_hold).to_numpy()
    if not h.parent.is_unique:
        raise ValueError("Overlapping parents in PS1 experiment")
    h["fold"] = -1
    base = h[h.role.eq("base")]
    for fold,(_,ix) in enumerate(StratifiedKFold(4,shuffle=True,random_state=952).split(base,base.survey+"_"+base.truth)):
        h.loc[base.iloc[ix].index,"fold"] = fold
    h.to_csv(OUT/"ps1_partitions.csv")
    h = h[h.eligible]
    bank = {}
    for k,path in [("P",PS1/"PS1_physical.csv.gz"),("G",PS1/"PS1_gp.csv.gz"),
                   ("S",OUT/"ps1_licu.csv.gz"),("L",PS1/"PS1_latent.csv.gz")]:
        part = pd.read_csv(path,index_col="object_id").loc[h.index]
        bank[k] = (part[LATENT] if k=="L" else part).to_numpy(float)
    evidence = pd.read_csv(OUT/"ps1_evidence.csv.gz")
    data = {k:Measurements(g) for k,g in evidence.groupby("view")}
    return h,bank,data


def run():
    h,bank,views = inputs()
    base = h.survey.eq("YSE") & h.role.eq("base")
    labels = h.truth.map(CL.index).to_numpy()
    extra_path = OUT/"additional_ps1_hosts.csv"
    extra = pd.read_csv(extra_path,index_col="object_id") if extra_path.exists() else None
    if extra is not None and extra.empty:
        extra = None
    if extra is not None:
        if set(extra.parent)&set(h.parent):
            raise ValueError("Expansion uses a previously assigned PS1 parent")
        extra_features = Measurements(pd.read_csv(OUT/"additional_ps1_evidence.csv.gz"))
    predictions,trace,training = [],[],[]
    for fold in [0,1,2,3,-1]:
        tr = np.flatnonzero(base & ((h.fold!=fold) if fold>=0 else True))
        te = np.flatnonzero((base & h.fold.eq(fold)) if fold>=0 else ~base)
        fit, test = h.iloc[tr],h.iloc[te]
        if set(fit.parent)&set(test.parent):
            raise ValueError("Parent in training and prediction")
        training.append(fit[["parent"]].assign(fold=fold))
        y = labels[tr]
        pop = prior(y)
        predictions.append(record(test,np.full((len(te),3),1/3),pop,"survey_prior",fold))
        for trial,keys in TRIALS.items():
            x = np.column_stack([bank[k] for k in keys])
            model = tree(x[tr],y)
            predictions.append(record(test,model.predict_proba(x[te]),pop,trial,fold))
        natural = tree(bank["L"][tr],y,False).predict_proba(bank["L"][te])
        predictions.append(record(test,adjust(natural,1/pop),pop,"D_natural",fold))
        # Minority subtypes pool into their own family at fewer than four training parents.
        tags = fit.truth+"/"+fit.subtype.fillna("unknown")
        tags = tags.where(tags.map(tags.value_counts()).ge(4),fit.truth+"/other").to_numpy()
        model = tree(bank["S"][tr],tags,False)
        u = model.predict_proba(bank["S"][te])
        sub = np.column_stack([u[:,[t.split("/")[0]==c for t in model.classes_]].sum(axis=1) for c in CL])
        predictions.append(record(test,adjust(sub,1/pop),pop,"C_subtypes",fold))
        full = views["full"]
        head = PhysicalHead(full.values.loc[fit.index].values,full.errors.loc[fit.index].values,y,full.groups)
        if extra is not None:
            more = Evidence(np.vstack([full.values.loc[fit.index],extra_features.values.loc[extra.index,full.features]]),
                            np.vstack([full.errors.loc[fit.index],extra_features.errors.loc[extra.index,full.features]]),
                            np.r_[y,extra.truth.map(CL.index)],full.groups)
            # Use the same population prior to isolate the contribution of added measurements.
            f,_ = more.factors(full.values.loc[test.index].values,full.errors.loc[test.index].values)
            predictions.append(record(test,softmax(f.sum(axis=2),axis=1),pop,"physical_expanded",fold))
        for view,table in views.items():
            q,n,pair = head.predict(table.values.loc[test.index].values,table.errors.loc[test.index].values)
            for model,values in q.items():
                predictions.append(physical_record(test,values,pop,model,fold,view,n,pair))
            f = pd.DataFrame(n,columns=GROUPS,index=test.index)
            for key,(odds,count) in pair.items():
                f[key+"_log_odds"],f[key+"_measurements"] = odds,count
            trace.append(f.assign(fold=fold,view=view))
    write_frames(predictions,"ps1_predictions.csv.gz")
    write_frames(trace,"ps1_trace.csv.gz")
    write_frames(training,"ps1_fit_parents.csv.gz")


if __name__=="__main__":
    with threadpool_limits(1):
        run()
