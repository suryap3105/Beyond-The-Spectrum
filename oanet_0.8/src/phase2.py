from common import *
from metrics import *
from phase1 import load
from scipy.stats import ks_2samp, fisher_exact
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve
import pandas as pd
import lightgbm as lgb

PROC=ROOT/"data/processed"
def panels():
    d,l,_=load()
    a=pd.concat([d.assign(period=0),l.assign(period=1)])
    assert a.index.is_unique and a.parent.is_unique
    a["year"]=pd.to_datetime(a.trigger,unit="D",origin="1858-11-17").dt.year
    return a
def inputs():
    m=panels()
    read=lambda f:pd.read_csv(f,index_col="oid",float_precision="round_trip").loc[m.index]
    h=read(PROC/"H_inputs.csv.gz")
    b=read(N6/"static_inputs.csv.gz")
    assert b.columns.tolist()==json.loads((ARCH/"configuration/feature_schema.json").read_text())["dense_fields"]
    aux=read(N6/"residual_inputs.csv.gz")
    assert len(h.columns)==121
    b["phase_sd"]=aux.phase_sd
    # Preserve native missing values and avoid duplicate transformations of the same field.
    for name,k in [("logn","n"),("logspan","span"),("logsnr","snr")]:
        np.testing.assert_allclose(aux[name],np.log1p(b[k].clip(lower=0)),atol=1e-7)
    for name,k,default in [("colour","color",0),("colour_err","err",.6),("fade","r_fade",0),("pairs","pairs",0)]:
        np.testing.assert_allclose(aux[name],b[k].fillna(default),atol=1e-7)
    assert np.array_equal(aux.missing_colour,b.color.isna()) and np.array_equal(aux.missing_dm15,b.r_dm15.isna())
    return m,h.join(b.add_prefix("B_"))

def loo(y,s,kind):
    n=len(y)
    out=[]
    for start in range(0,n,48):
        which=np.arange(start,min(n,start+48))
        w=np.ones((len(which),n),int)
        w[np.arange(len(which)),which]=0
        out.append(ranks(np.asarray(y,int),np.asarray(s,float),w,kind))
    return np.concatenate(out)

def domain():
    registered("preregistration/2026-12-20_drift.md")
    m,x=inputs()
    y=m.period.to_numpy()
    scores=np.zeros(len(y))
    splits=np.full(len(y),-1)
    gains=[]
    for k,(train,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(x,y)):
        assert set(m.parent.iloc[train]).isdisjoint(m.parent.iloc[val])
        model=lgb.LGBMClassifier(n_estimators=120,learning_rate=.05,num_leaves=15,min_child_samples=20,
              deterministic=True,force_col_wise=True,n_jobs=2,random_state=SEED+k,verbosity=-1)
        model.fit(x.iloc[train],y[train])
        scores[val]=model.predict_proba(x.iloc[val])[:,1]
        splits[val]=k
        gain=model.booster_.feature_importance(importance_type="gain")
        gains.append(gain/gain.sum())
    assert min(splits)==0
    pred=m[["parent","period","truth","branch","year"]].assign(split=splits,score=scores)
    save(pred,"period_oof.csv",True)
    importance=pd.DataFrame(np.array(gains).T,index=x.columns,columns=[f"split{k}" for k in range(5)])
    importance["mean_gain"]=importance.mean(axis=1)
    save(importance.rename_axis("feature"),"period_gain.csv",True)
    auc=boot(y,scores,"AUC")
    deletion=loo(y,scores,"AUC")
    result=dict(n=len(m),earlier=(y==0).sum(),later=y.sum(),auc=auc[0],low=interval(auc[1:])[0],
           high=interval(auc[1:])[1],valid=np.isfinite(auc[1:]).sum(),loo_min=deletion.min(),loo_max=deletion.max())
    save(pd.DataFrame([result]),"period_auc.csv")
    print(result)
def gain():
    importance=pd.read_csv(OUT/"period_gain.csv").sort_values(["mean_gain","feature"],ascending=[False,True])
    save(importance.head(20),"period_top20.csv")
    print(importance[["feature","mean_gain"]].head(20).to_string(index=False))
def ks():
    m,x=inputs()
    rows=[]
    for key,col in x.items():
        a,b=[col[m.period==k].dropna() for k in [0,1]]
        d,p=ks_2samp(a,b,method="asymp") if len(a) and len(b) else (np.nan,np.nan)
        rows.append(dict(feature=key,n_old=len(a),n_later=len(b),missing_old=1-len(a)/(m.period==0).sum(),
            missing_later=1-len(b)/(m.period==1).sum(),median_old=a.median(),median_later=b.median(),D=d,p=p))
    frame=pd.DataFrame(rows)
    mask=frame.p.notna()
    frame.loc[mask,"p_BH"]=multipletests(frame.loc[mask,"p"],method="fdr_bh")[1]
    save(frame.sort_values("D",ascending=False),"ks.csv")
    print(mask.sum(),frame.p_BH.lt(.05).sum())
def survey():
    m=panels()
    joint=pd.read_csv(P/"v101s/results/joint_parents.csv",index_col=0)
    bts=pd.read_csv(P/"v101s/sources/additional/bts_all.csv",low_memory=False)
    bts=bts[~bts.ZTFID.duplicated(False)].set_index("ZTFID")
    m["depth"]=joint.med_depth.reindex(m.index)
    m["z"]=pd.to_numeric(m.redshift.where(m.period==1,bts.redshift.reindex(m.index)),errors="coerce")
    v=pd.read_csv(PROC/"old_visits.csv.gz")
    assert set(v.oid)==set(m.index)
    v["year"]=v.oid.map(m.year)
    v=v.sort_values(["oid","mjd"])
    v["gap"]=v.groupby("oid").mjd.diff()
    v["mag"]=27.5-2.5*np.log10(v.flux.where(v.flux>0))
    stat=[]
    for year,a in m.groupby("year"):
        t=v[v.year==year]
        z=a.z.dropna()
        stat.append(dict(year=year,N=len(a),median_visits=t.groupby("oid").size().median(),
          gap50=t.gap.median(),gap90=t.gap.quantile(.9),frac_g=t.band.eq(0).mean(),frac_r=t.band.eq(1).mean(),
          frac_i="not retained",depth=a.depth.median() if a.depth.notna().any() else np.nan,depth_N=a.depth.count(),
          median_peak_mag=t.groupby("oid").mag.min().median(),z_N=len(z),z10=z.quantile(.1),z50=z.median(),z90=z.quantile(.9)))
    save(pd.DataFrame(stat),"survey_year.csv")
    print(pd.DataFrame(stat).round(3).to_string(index=False))
def labels():
    m=panels()
    c=pd.crosstab(m.year,m.truth)
    b=pd.crosstab(m.year,m.branch.where(m.truth.eq("Ibc"))).reindex(c.index,fill_value=0)
    counts=c.join(b)
    counts["Ibc_fraction"]=[prop(int(k),int(n)) for k,n in zip(c.Ibc,c.sum(axis=1))]
    save(counts,"classes_year.csv",True)
    ibc=m[m.truth=="Ibc"].copy()
    ibc["ordinary"]=ibc.branch.isin(["Ib","Ic"])
    tab=pd.crosstab(ibc.period,ibc.ordinary)
    p=fisher_exact(tab.values).pvalue
    supplement=pd.read_csv(P/"v10_nppp/results/sensitivity/panel.csv",index_col="oid").drop(m.index[m.period==1])
    back=pd.read_csv(P/"v101_102i/backfill.csv")
    matched=supplement.parent.isin(back.loc[back.prior&~back.eligible,"parent"])
    assert matched.all()
    table=pd.DataFrame([dict(period=k,ordinary=int(t[True]),total=int(t.sum()),share=prop(int(t[True]),int(t.sum())),
            Fisher_p=p) for k,t in tab.iterrows()])
    save(table,"selection_shift.csv")
    save(supplement[["parent","branch"]].assign(prior_registry=matched),"prior_supplement.csv",True)
    print(counts.to_string(),table.to_string(),supplement.branch.value_counts(),sep="\n")
if __name__=="__main__":
    for i,func in enumerate((domain,gain,ks,survey,labels),1):
        if len(sys.argv)==1 or str(i)==sys.argv[1]:
            with run(2,f"2.{i}"):
                func()
