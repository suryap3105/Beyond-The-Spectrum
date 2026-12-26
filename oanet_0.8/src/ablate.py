"""Out-of-fold replication of the balanced residual model. H is always the original offset."""
from phase2 import *
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer

def ridge(a,h,t,train,test,seed):
    # Same bounded Newton steps, balanced bootstrap weighting and ridge as N6/tail6.
    mu=a[train].mean(0)
    scale=np.maximum(.1,a[train].std(0))
    v=np.c_[((a-mu)/scale).clip(-4,4),np.ones(len(a))]
    x,y=v[train],t[train].astype(float)
    if not y.any() or y.all():
        return np.zeros(len(test))
    w=np.random.default_rng(seed).exponential(size=len(y))*np.where(y,len(y)/(2*y.sum()),len(y)/(2*(len(y)-y.sum())))
    beta=np.zeros(v.shape[1])
    for _ in range(10):
        p=expit(x@beta+h[train])
        step=np.linalg.solve((x.T*(p*(1-p)*w))@x+6*np.eye(len(beta)),x.T@((p-y)*w)+6*beta)
        beta-=step/max(1,np.linalg.norm(step)/1.5)
        if step@step<1.e-11:break
    return (v[test]@beta).clip(-3,3)*.5

def ablate():
    registered("preregistration/2026-12-20_drift.md")
    m=panels()
    d,l,t=load()
    partition=pd.read_csv(OUT/"period_oof.csv",index_col="oid").loc[m.index,"split"].to_numpy()
    gain=pd.read_csv(OUT/"period_gain.csv",index_col="feature").filter(regex="^split")
    gain=gain[gain.index.str.startswith("B_")]
    gain.index=gain.index.str[2:]
    dense=t[t.quality & t.role.eq("crossfit")]
    assert set(dense.parent).isdisjoint(m.parent)
    raw=pd.read_csv(N6/"static_inputs.csv.gz",index_col="oid",float_precision="round_trip")
    # Forest bootstrap positions refer to the original N5 roles table order.
    role=pd.read_csv(P/"v10_n5/results/roles.csv",index_col="oid")
    dense=role.loc[role.quality & role.role.eq("crossfit")]
    assert raw.index[:len(dense)].equals(dense.index)
    aux=pd.read_csv(N6/"residual_inputs.csv.gz",index_col="oid",float_precision="round_trip").loc[m.index]
    aux_src=["n","span","snr","color","color","err","phase_sd","pairs","r_fade","r_dm15"]
    h=pd.read_csv(P/"v10_n5/results/historical_H.csv.gz").pivot(index="oid",columns="rotation",values="Ibc").loc[l.index]
    hs=np.vstack([np.tile(pd.read_csv(P/"v10_n5/results/H_oof.csv",index_col="oid").score.loc[d.index].values[:,None],(1,5)),h.values])
    support=(raw.loc[m.index].nights.ge(2)&raw.loc[m.index].sn3.ge(2)).values & np.isfinite(hs).all(1)
    hs=np.where(np.isfinite(hs),logit(hs.clip(.0001,.9999)),-12)
    archive=pd.read_csv(ARCH/"predictions/scores.csv",index_col="oid").loc[m.index]
    np.testing.assert_allclose(archive.A,hs.mean(1),atol=1.e-7)
    truth=m.truth.eq("Ibc").values
    folds=m.fold.to_numpy()
    draws=pd.read_csv(N6/"sample_indices.csv.gz",index_col="seed")
    assert len(draws)==20 and draws.shape[1]==len(dense)
    predictions=m[["parent","period","truth"]].assign(outer=partition,archived_B=archive.B)
    audit=[]
    for remove in [0,5,10,20]:
        scores=np.zeros(len(m))
        groups={}
        for outer in range(5):
            omit=tuple(sorted(gain[f"split{outer}"].sort_values(ascending=False,kind="stable").index[:remove]))
            groups.setdefault(omit,[]).append(outer)
            audit.append(dict(outer=outer,k=remove,features=" ".join(omit)))
        for omit,outs in groups.items():
            fields=[c for c in raw if c not in omit]
            X=raw.loc[dense.index,fields].to_numpy(float)
            X[~np.isfinite(X)]=np.nan
            U=raw.loc[m.index,fields].to_numpy(float)
            U[~np.isfinite(U)]=np.nan
            au=aux.iloc[:,[name not in omit for name in aux_src]].to_numpy(float)
            for seed,draw in draws.iterrows():
                ix=draw.to_numpy(int)
                imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
                forest=ExtraTreesClassifier(n_estimators=80,max_features=.65,min_samples_leaf=4,
                        class_weight="balanced",random_state=int(seed),n_jobs=1)
                forest.fit(imputer.fit_transform(X[ix]),dense.y.to_numpy()[ix])
                p=forest.predict_proba(imputer.transform(U))
                cc=1-p[:,0]
                env=(p[:,2]/np.maximum(1.e-9,cc)).clip(0,1)
                design=np.c_[logit(cc.clip(.001,.999)),logit(env.clip(.001,.999)),au,
                          np.sqrt(cc*(1-cc)),np.sqrt(env*(1-env))]
                for outer in outs:
                    for k in range(5):
                        tr=np.flatnonzero((folds==k)&(partition!=outer)&(m.period.values==0))
                        te=np.flatnonzero(((folds==k)|(m.period.values==1))&(partition==outer))
                        assert len(tr) and not np.intersect1d(te,tr).size and not m.period.iloc[tr].any()
                        delta=ridge(design,hs[:,k],truth,tr,te,[int(seed),outer,k])
                        scores[te]+=(hs[te,k]+delta*support[te])/len(draws)/np.where(m.period.values[te]==1,5,1)
            print("k",remove,"splits",outs,flush=True)
        predictions["drop"+str(remove)]=scores
    save(pd.DataFrame(audit),"ablation_features.csv")
    save(predictions,"ablation_scores.csv")
    evaluate(predictions)
def evaluate(predictions):
    rows=[]
    cut=json.loads((ARCH/"configuration/thresholds.json").read_text())["B"]["binding"]
    for panel,v in predictions.groupby("period"):
        y=v.truth.eq("Ibc").to_numpy()
        ref=boot(y,v.drop0)
        refloo=loo(y,v.drop0,"AP")
        for key in ["archived_B","drop0","drop5","drop10","drop20"]:
            ap=boot(y,v[key])
            delta=ap-ref
            bounds=np.nanpercentile(delta[1:],[2.5/3,100-2.5/3])
            dl=loo(y,v[key],"AP")-refloo
            call=v[key].to_numpy()>cut
            rows.append(dict(panel=["development","later"][panel],model=key,AP=estimate(ap),delta=estimate(delta),
                family_low=bounds[0],family_high=bounds[1],loo_low=dl.min(),loo_high=dl.max(),
                recall=prop(int((call&y).sum()),int(y.sum())),FP=(call&~y).sum(),valid=np.isfinite(delta[1:]).sum()))
    frame=pd.DataFrame(rows)
    save(frame,"ablation.csv")
    print(frame.to_string(index=False))
if __name__=="__main__":
    with run(2,"2.6"):
        ablate()
