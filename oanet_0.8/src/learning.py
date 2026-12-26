"""Calendar-ordered inner fitting. All validation predictions precede calibration or threshold selection."""
from approved import *
from protocol import before,cutoff
from g4_amendment import POOL
from scipy.special import expit,logit
import pandas as pd, numpy as np,lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from itertools import product

GRID=list(product([7,15],[80,160]))
def fields(stable):
    band=["duration","rise","decline","peak_flux"]+(["fractional_rate_10","fractional_rate_30"] if stable else ["amplitude","beta","chi2_red","success"])
    return [b+"_"+k for b in "gr" for k in band]+["g_minus_r_"+str(k) for k in (0,10,30)]

def read_features():
    t=pd.read_parquet("data/processed/dev_features.parquet")
    assert t.index.is_unique and t.peak_year.max()==2023 and t.index.name=="parent"
    t["y"]=t.family.eq("Ibc").astype(int)
    return t.sort_index()

def sets(t,year):
    fit=t[(t.peak_year<year)&(t["last"]<before(year))]
    val=t[t.peak_year==year]
    assert fit.index.intersection(val.index).empty and fit["last"].max()<before(year)
    return fit,val

def augmented(fit,year):
    copies=pd.read_parquet(f"data/processed/train_copies_{year}.parquet")
    assert (copies.groupby("parent").size().eq(3)).all() and set(copies.parent)==set(fit.index)
    a=copies.set_index("parent").join(fit[["family","y"]],validate="many_to_one")
    return pd.concat([fit,a],axis=0)

def train_model(train,features,params,stage):
    X=train[features].to_numpy(float)
    y=train.y.to_numpy() if stage!="nonIa" else train.family.ne("Ia").to_numpy(int)
    # Equal weight by parent, then class-balance within this stage only.
    w=1/train.groupby(level=0).y.transform("size").to_numpy(float)
    if len(np.unique(y))<2:return float(y[0])
    totals=np.bincount(y,weights=w)
    w=w*w.sum()/(2*totals[y])
    config=dict(objective="binary",learning_rate=.05,num_leaves=params[0],min_data_in_leaf=20,
        lambda_l2=1.,seed=SEED,num_threads=1,force_col_wise=True,deterministic=True,verbosity=-1)
    data=lgb.Dataset(X,label=y,weight=w,feature_name=features)
    return lgb.train(config,data,num_boost_round=params[1])

def train(fit,name,params,opts):
    if name=="prior":return [float(fit.y.mean())]
    if name=="logit":
        if fit.y.nunique()<2:return [float(fit.y.iloc[0])]
        return [make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=SEED)).fit(fit[["peak0","peak1","span"]],fit.y)]
    cols=fields("fixed_phase" in opts)
    if "two_stage" in opts:
        return [train_model(fit,cols,params,"nonIa"),train_model(fit[fit.family!="Ia"],cols,params,"Ibc")]
    return [train_model(fit,cols,params,"Ibc")]

def predict(models,frame,opts):
    p=np.ones(len(frame))
    for model in models:
        if isinstance(model,float):p*=model
        elif isinstance(model,lgb.Booster):
            cols=fields("fixed_phase" in opts)
            assert model.feature_name()==cols
            p*=model.predict(frame[cols].to_numpy(float),num_threads=1)
        else:p*=model.predict_proba(frame[["peak0","peak1","span"]])[:,1]
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    return p

def tune(fit,preds,grid):
    # Inputs are predictions on inner calendar years, each trained with its own earlier history.
    common=fit.index.intersection(preds.index)
    eligible=fit.loc[common]
    good=[]
    for year,v in eligible.groupby("peak_year"):
        if year in POOL and v.y.nunique()==2 and sets(fit,year)[0].y.nunique()==2:
            good.extend(v.index)
    if not good or len(grid)==1:return grid[0],len(good)
    values=[average_precision_score(fit.loc[good].y,preds.loc[good,str(k)]) for k in grid]
    return grid[int(np.argmax(values))],len(good)

def previous(fit,oof):
    ids=fit.index.intersection(oof.index)
    good=fit.loc[ids]
    good=good[good.peak_year.isin(POOL)]
    return oof.loc[good.index[good.peak_year==good.peak_year.max()]]

def calibration(previous_scores):
    s=previous_scores
    if s.empty or s.y.nunique()<2:return None
    x=logit(s.raw.clip(.0001,.9999).to_numpy())[:,None]
    m=LogisticRegression(C=1.,max_iter=1000,random_state=SEED).fit(x,s.y)
    if m.coef_[0,0]<=0:return None
    return float(m.coef_[0,0]),float(m.intercept_[0])

def transform(p,cal):
    if cal is None:return p
    return expit(cal[0]*logit(np.clip(p,.0001,.9999))+cal[1])

def policy(prior,platt):
    cal=calibration(prior) if platt else None
    cut=cutoff(prior.y,prior.raw) if len(prior) else np.inf
    return cal,float(transform(cut,cal)) if np.isfinite(cut) else np.inf

def evaluate(name,opts=()):
    t=read_features()
    grid=GRID if name not in ("logit","prior") else [(0,0)]
    history=pd.DataFrame(columns=[str(k) for k in grid],dtype=float)
    outputs=[]; log=[]
    for year in [2019,*POOL]:
        fit,val=sets(t,year)
        params,n=tune(fit,history,grid)
        prior=previous(fit,pd.concat(outputs)) if outputs else None
        cut=policy(prior,False)[1] if prior is not None else np.inf
        table=augmented(fit,year) if "dropout" in opts else fit
        assert set(table.index).isdisjoint(val.index)
        frame=pd.DataFrame(index=val.index)
        for k in grid:
            models=train(table,name,k,opts)
            p=predict(models,val,opts)
            frame[str(k)]=p
            log.append(dict(arm=name,year=year,parents=len(fit),train_rows=len(table),inner_parents=n,leaves=k[0],
                trees=k[1],selected=k==params,constant_prediction=np.ptp(p)==0,prior_stage=any(isinstance(model,float) for model in models),
                max_leaves=max([tree["num_leaves"] for model in models if isinstance(model,lgb.Booster) for tree in model.dump_model()["tree_info"]],default=0)))
        history=pd.concat([history,frame])
        o=val[["oid","y","family","type","source"]].copy()
        o["fold"]=year
        o["raw"]=o["score"]=frame[str(params)]
        o["cut"]=cut
        o["call"]=o.score>=cut
        outputs.append(o)
    out=pd.concat(outputs)
    assert out.index.is_unique and set(out.index)==set(t.index[t.peak_year>2018])
    save(out,f"oof_{name}.csv",True)
    save(pd.DataFrame(log),f"tuning_{name}.csv")
    save(history,f"inner_{name}.csv",True)
    print(name,len(out),out.groupby("fold").raw.nunique().to_dict())
    return out

if __name__=="__main__":
    approved()
    for name in sys.argv[1:]:
        if name not in ["villar","prior","logit"]:raise ValueError(name)
        with run(5,"5.2" if name=="villar" else "5.3-"+name,PLAN):
            evaluate(name)
