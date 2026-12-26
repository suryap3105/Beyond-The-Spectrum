"""Audit the physical identities, temporal controls, saved predictions and rank metrics."""
from base import *
from score import inputs,groups
from probes import matrix
from sklearn.metrics import average_precision_score,roc_curve

def run():
    verify_base()
    h,y,te,prob=inputs()
    _,x,_,_=dataset()
    sets=groups(h,y,te)
    h0=h.iloc[te].copy()
    h0["aliases"]=h0.index+"|"+h0.parent
    train_rows=h[h.archival]
    assert h.index.is_unique and h.parent.is_unique
    assert not veto(train_rows,h0).any()
    assert not veto(train_rows,protected()).any()
    assert not (train_rows.ambiguous|train_rows.v97|train_rows.protected).any()
    assert h[h.dated].label_available_mjd.le(DATE).all()
    assert not h[h.date_unknown].dated.any()
    assert not train_rows["sample"].eq("future").any()
    assert h[h.dated].available_mjd.le(DATE).all()
    assert h[h.dated].ok_gr.all()
    evidence=pd.read_csv(R/"report_matches.csv")
    accepted=evidence[evidence.exact].sort_values("mjd").drop_duplicates("object_id").set_index("object_id")
    adm=accepted.loc[h.index[h.new_dated]]
    assert adm.sep_arcsec.le(3).all() and adm.spectra.ge(1).all() and adm.mjd.le(DATE).all()
    assert adm.subtype.eq(h.subtype.reindex(adm.index)).all()
    assert adm.url.str.fullmatch(r"https://www\.wis-tns\.org/(index\.php/)?object/20[0-9]{2}[a-z]+/?").all()
    assert adm.apply(lambda r:r.url.rstrip("/").endswith("/"+r.parent),axis=1).all()
    assert h.loc[adm.index,"bts_match"].all() and not h.loc[adm.index,"disputed"].any()
    assert np.isfinite(h.year.iloc[te]).all()
    folds=pd.read_csv(R/"oof.csv.gz")
    fits=pd.read_csv(R/"fit.csv")
    assert not folds.duplicated(["key","object_id"]).any()
    assert not set(folds.object_id)&set(h0.index)
    assert folds.groupby("object_id").fold.nunique().max()==1
    assert folds.groupby("key").size().eq(fits.set_index("key").train).all()
    assert np.allclose(folds[CL].sum(axis=1),1)
    for key,rows in folds.groupby("key"):
        arm=key.split("__")[1]
        if arm!="undated_sensitivity":assert h.loc[rows.object_id,"dated"].all()
        if arm=="original":assert h.loc[rows.object_id,"original"].all()
    metadata=R/"fit.csv"
    feature_data=matrix(x,"gr+z")
    output=[]
    for path in sorted((R/"models").glob("*.joblib")):
        cp=joblib.load(path)
        p,d=prob[path.stem]
        j=d>=0
        q=calibrated(cp["estimator"].predict_proba(feature_data[te[j]]),cp["temp"])
        assert np.allclose(q,p[j],rtol=0,atol=1e-12)
        assert np.array_equal(decisions(q,cp["cut"]),d[j])
        output.append(dict(model=path.stem,n=sum(j),max_abs=np.max(abs(q-p[j]))))
    pd.DataFrame(output).to_csv(R/"checkpoint_replay.csv",index=False)
    control=pd.read_csv(V/"results/metrics.csv").query("subset=='matched'").set_index("arm")
    reference=pd.read_csv(R/"metrics.csv")
    for arm in ["F0","V10","V9.9","B0.50"]:
        row=reference[(reference.key==arm)&(reference.group=="matched")].iloc[0]
        for k in ["TP","FP","AP","loss","recall","low","supported_Ibc"]:
            assert np.isclose(row[k],control.loc[arm,k])
    for key,(p,d) in prob.items():
        assert np.isnan(p[d<0]).all() and np.isfinite(p[d>=0]).all() and (p[d>=0]>=0).all()
        assert np.allclose(p[d>=0].sum(1),1)
        for group in ["matched","extra","usable"]:
            j=sets[group]&(d>=0)
            if not j.any():continue
            truth,score=y[te[j]]==2,p[j,2]
            ap,_,low=curve(y[te[j]],score)
            f,t,_=roc_curve(truth,score,drop_intermediate=False)
            assert np.isclose(ap,average_precision_score(truth,score)) and np.isclose(low,t[f<=.02].max())
    # Preserve the benchmark exactly on its support. Never choose a fallback from later metrics.
    stats=[]
    p0,d0=prob["F0"]
    for key in ["F0","V10","lgb__original__gr+z","lgb__dated__gr+z","extra__original__gr+z","extra__dated__gr+z"]:
        q,e=prob[key]
        p,d=p0.copy(),d0.copy()
        use=(d0<0)&(e>=0)
        p[use],d[use]=q[use],e[use]
        assert np.array_equal(d[d0>=0],d0[d0>=0])
        for group,mask in [("in_scope",sets["enrolled"]),("2025",sets["enrolled"]&(h0.year.values==2025)),
                           ("2026",sets["enrolled"]&(h0.year.values==2026))]:
            stats.append(dict(extension=key,period=group,**metrics(y[te][mask],p[mask],d[mask])))
    pd.DataFrame(stats).to_csv(R/"extension.csv",index=False)
    table=[]
    for label,j in [("Original",h.original),("Dated additions",h.new_dated),("Expanded",h.dated),
                    ("Later",(h["sample"]=="future")&h.ok_gr&(y>=0))]:
        for group,f in [("extra",~h.prior_support),("matched",h.prior_support)]:
            mask=j&f
            row={cl:int(sum(mask&(y==i))) for i,cl in enumerate(CL)}
            table.append(dict(pool=label,group=group,n=sum(mask),**row,prevalence=row["Ibc"]/sum(mask)))
    pd.DataFrame(table).to_csv(R/"mix.csv",index=False)
    replay=pd.read_csv(R/"replay.csv")
    assert (replay.passed==replay.n).all() and replay.decisions.all()
    print("Verified frozen controls, group membership, registry joins, OOF separation, rank metrics and checkpoints.",flush=True)
    print(pd.DataFrame(stats).query("period=='in_scope'")[["extension","TP","FP","recall","precision","FPR"]].round(4).to_string(index=False))
    print("Maximum checkpoint replay error",max(row["max_abs"] for row in output))
if __name__=="__main__":run()
