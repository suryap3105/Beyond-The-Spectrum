"""Independent historical YSE branch. Use archived pair assignments, never flux-selected extras."""
from common8 import *
from bands7 import score,measured
from sklearn.metrics import average_precision_score,roc_auc_score

def weights(y):
    w=np.ones((2001,len(y)))
    rng=np.random.default_rng(8815)
    for mask in [y,~y]:
        n=sum(mask)
        w[1:,mask]=rng.multinomial(n,np.ones(n)/n,size=2000)
    return w

def stats(y,v,w):
    # Collapse exact score ties. Bootstrap multiplicities operate on whole parents.
    rank=np.unique(-v,return_inverse=True)[1]
    bins=np.eye(rank.max()+1)[rank]
    p=(w*y)@bins
    n=(w*~y)@bins
    tp=p.cumsum(1)
    fp=n.cumsum(1)
    ap=(p*tp/np.maximum(tp+fp,1)).sum(1)/y.sum()
    auc=((tp-.5*p)*n).sum(1)/(y.sum()*(~y).sum())
    limit=32/1410
    dx=np.clip(limit*(~y).sum()-(fp-n),0,n)
    frac=dx/np.maximum(n,1)
    area=((tp-p+frac*p/2)*dx).sum(1)/(y.sum()*(~y).sum())
    pauc=.5*(1+(area-.5*limit**2)/(limit-.5*limit**2))
    hits=(p*(fp<=num(sum(~y),"binding"))).sum(1)
    call=ranked(v,y,"binding")
    np.testing.assert_allclose([ap[0],auc[0],pauc[0],hits[0]],[average_precision_score(y,v),
                              roc_auc_score(y,v),roc_auc_score(y,v,max_fpr=limit),sum(call&y)])
    return dict(AP=ap,AUC=auc,pAUC=pauc,TP=hits,FP=(n*(fp<=num(sum(~y),"binding"))).sum(1))

def materialize():
    photo=pd.read_csv(V/"yse_phot.csv.gz")
    pairs=pd.read_csv(S/"band_pairs.csv",float_precision="round_trip")
    old=pd.read_csv(S/"band_parents.csv").set_index("parent")
    meta=read(V/"yse.csv")
    bank=np.load(R/"v10_n/results/bank.npz")["flux"].transpose(1,2,0).copy()
    assert len(pairs)==1364 and pairs.gr_index.is_unique and pairs.i_index.is_unique
    rows=[];selected=[]
    for name,r in old.iterrows():
        z=meta.loc[name]
        u=photo[photo.parent.eq(name)&photo.mjd.between(z.trigger-1e-6,z.trigger+90)].sort_values("mjd")
        core=u[u.band.isin(["X","Y"])]
        assert len(core)==r.n_core
        q=pairs[pairs.parent.eq(name)].copy()
        q["mid"]=(q.gr_day+q.i_day)/2
        q=q.sort_values(["mid","abs_days","gr_index","i_index"])
        assert len(q)==r.matched
        assert set(q.gr_index)<=set(u[u.band.isin(["g","r"])].index) and set(q.i_index)<=set(u[u.band.eq("i")].index)
        for k in ["gr","i"]:
            np.testing.assert_allclose(photo.loc[q[k+"_index"],"mjd"].values-z.trigger,q[k+"_day"],atol=1e-8)
        early=q[q[["gr_day","i_day"]].max(axis=1)<20].head(1)
        late=q[q[["gr_day","i_day"]].min(axis=1)>=20].head(1)
        record=dict(parent=name,truth=r.truth,subtype=r.subtype,group=r.group,trigger=z.trigger,core_n=len(core),
            matched=len(q),early=len(early),late=len(late),both_phases=bool(len(early) and len(late)))
        cache={}
        for tag,pick,band in [("core",q.head(0),"gr"),("gr1",q.head(1),"gr"),("i1",q.head(1),"i"),
                  ("gr2",q.head(2),"gr"),("i2",q.head(2),"i"),("early_gr",early,"gr"),
                  ("early_i",early,"i"),("late_gr",late,"gr"),("late_i",late,"i")]:
            idx=tuple(pick[band+"_index"].tolist())
            for ix in idx:
                selected.append(dict(parent=name,arm=tag,exposure_index=ix,band=photo.at[ix,"band"],
                    day=photo.at[ix,"mjd"]-z.trigger,sigma=photo.at[ix,"sigma"]))
            d=u[u.index.isin(list(core.index)+list(idx))]
            assert len(d)==len(core)+len(idx)
            if idx not in cache:cache[idx]=score(bank,d,z)
            record[tag+"_n"]=len(idx)
            record[tag+"_envelope"],record[tag+"_Ibc"]=cache[idx]
            if tag=="core":
                np.testing.assert_allclose(cache[idx],[r.core_envelope,r.core_Ibc],atol=1e-6)
            if tag=="i2":record.update({"two_"+k:v for k,v in measured(d,z).items()})
        for k in ["ri","ri_rate","i_decline","i_bend","r_decline","r_bend"]:
            record["all_"+k]=r["matched_"+k]
            record["all_"+k+"_se"]=r["matched_"+k+"_se"]
        rows.append(record)
    df=pd.DataFrame(rows)
    assert len(df)==202 and df.parent.is_unique and df.i2_n.equals(df.gr2_n)
    return df,selected

def run():
    baseline_check()
    d,selection=materialize()
    result=[];direct=[];coverage=[];evolution=[]
    labels={"Ibc vs II":(d.truth.eq("Ibc"),d.truth.eq("II")),"Ib vs II":(d.subtype.eq("SN Ib"),d.truth.eq("II")),
            "Ic vs II":(d.subtype.eq("SN Ic"),d.truth.eq("II")),"Ic-BL vs II":(d.subtype.eq("SN Ic-BL"),d.truth.eq("II")),
            "ordinary vs II":(d.group.eq("ordinary"),d.truth.eq("II")),
            "ordinary vs peculiar Ia":(d.group.eq("ordinary"),d.group.eq("peculiar_Ia")),
            "Ibc vs all":(d.truth.eq("Ibc"),d.truth.ne("Ibc"))}
    for task,(positive,negative) in labels.items():
        x=d[positive|negative]
        field="envelope" if task.endswith("vs II") else "Ibc"
        for side,m in [("positive",positive),("negative",negative)]:
            q=d[m]
            coverage.append(dict(task=task,side=side,N=len(q),one=sum(q.matched>=1),two=sum(q.matched>=2),
                early=sum(q.early),late=sum(q.late),both=sum(q.both_phases)))
        for cohort,q in [("all",x),("two_pairs",x[x.matched.ge(2)]),("both_phases",x[x.both_phases])]:
            y=q.truth.eq("Ibc").to_numpy()
            arms=["core","gr1","i1","gr2","i2"] if cohort!="both_phases" else ["early_gr","early_i","late_gr","late_i"]
            if not (y.any() and (~y).any()):continue
            w=weights(y)
            s={k:stats(y,q[k+"_"+field].values,w) for k in arms}
            contrasts=[("core","gr1"),("core","i1"),("core","i2"),("gr1","i1"),("i1","i2"),("gr2","i2")]
            if cohort=="both_phases":contrasts=[("early_gr","early_i"),("late_gr","late_i"),("early_effect","late_effect")]
            for control,test in contrasts:
                row=dict(task=task,sample=cohort,positive=sum(y),negative=sum(~y),control=control,test=test)
                for metric in ["AP","AUC","pAUC","TP","FP"]:
                    if test=="late_effect":
                        a,b=[s[t+"_i"][metric]-s[t+"_gr"][metric] for t in ["early","late"]]
                    else:a,b=s[control][metric],s[test][metric]
                    lo,hi=np.quantile((b-a)[1:],[.025,.975])
                    row.update({metric+"_control":a[0],metric+"_test":b[0],metric+"_delta":b[0]-a[0],metric+"_low":lo,metric+"_high":hi})
                result.append(row)
        for sample in ["two","all"]:
            paired=x.dropna(subset=[sample+"_ri",sample+"_ri_rate"])
            y=paired.truth.eq("Ibc").to_numpy()
            row=dict(task=task,measurement=sample,positive=sum(y),negative=sum(~y))
            if y.any() and (~y).any():
                w=weights(y)
                static,rate=[stats(y,paired[sample+k].to_numpy(),w)["AUC"] for k in ["_ri","_ri_rate"]]
                row.update(static_AUC=static[0],rate_AUC=rate[0],delta=rate[0]-static[0],
                     low=np.quantile((rate-static)[1:],.025),high=np.quantile((rate-static)[1:],.975))
            evolution.append(row)
            for k in ["ri","ri_rate","i_decline","i_bend","r_decline","r_bend"]:
                col=sample+"_"+k
                v=x[col] if col in x else pd.Series(np.nan,index=x.index)
                ok=v.notna()
                y=x.loc[ok,"truth"].eq("Ibc").to_numpy()
                row=dict(task=task,measurement=sample,feature=k,positive=sum(y),negative=sum(~y),
                    median_error=x.loc[ok,col+"_se"].median() if ok.any() else np.nan)
                if y.any() and (~y).any():
                    r=stats(y,v[ok].values,weights(y))["AUC"]
                    row.update(AUC=r[0],low=np.quantile(r[1:],.025),high=np.quantile(r[1:],.975))
                direct.append(row)
    m=pd.DataFrame(result)
    csv(OUT/"band_arms.csv",d);csv(OUT/"band_exposures.csv",selection);csv(OUT/"band_contrasts.csv",m)
    csv(OUT/"band_direct_features.csv",direct);csv(OUT/"band_coverage.csv",coverage)
    csv(OUT/"band_colour_evolution.csv",evolution)
    primary=m[(m["sample"]=="all")&m.control.isin(["gr1","gr2"])]
    phase=m[m.test.eq("late_effect")]
    columns=["task","positive","negative","control","test","AP_delta","AP_low","AP_high","pAUC_delta","pAUC_low","pAUC_high","TP_control","TP_test"]
    write(OUT/"band_followup.md","\n".join(["# Matched exposure follow-up","",
        f"All 202 historical YSE parents retain the original trigger and day-90 window. The ZTF core is identical. Of 1,364 one-to-one matches, the earliest one or two ordered by midpoint were used for each parent. {sum(d.matched>=1)} parents have one pair or more, {sum(d.matched>=2)} have two and {sum(d.both_phases)} have pairs in both phases. No flux or outcome was used in choosing the additional visits. No measurement is copied to fill an empty slot.","",
        "## Equal-count contrasts","",
        "Differences subtract the same number of extra PS1 g/r visits from extra PS1 i. Both sides retain all parents, falling back to the same available count. All intervals use 2,000 paired class-stratified parent resamples. The binding ranking permits only one false alert for 53 II negatives and zero for eight peculiar Ia. The resulting partial area is particularly unstable.","",
        mdtable(primary[columns]),"","## Does the effect depend on phase?","",
        "Compare the earliest eligible pair entirely before day 20 and the earliest entirely at or after day 20 on the same parents with both. The contrast is late minus early in the incremental effect of i versus g/r. Trigger day is an observing-time proxy. The light curve maximum need not coincide with it.","",
        mdtable(phase[["task","positive","negative","AP_delta","AP_low","AP_high","pAUC_delta","pAUC_low","pAUC_high"]]),
        "","## Availability and morphology","",mdtable(pd.DataFrame(coverage)),
        "","The two-i arm can measure r−i, colour evolution and decline when detections permit. Three distinct i detections are required for curvature. The all-matched measurement sensitivity supplies those when available. AUC in the feature table assumes higher values predict Ibc, with no direction selection. Measurement errors condition on the selected epochs. Extra depth, exact time, missing coverage and tiny subtype samples can affect these comparisons.",
        "","[Colour evolution versus static colour](band_colour_evolution.csv) compares their AUCs only where both were measured on identical parents. The paired difference measures a change of ordering. It cannot establish the incremental contribution of a jointly fitted model. The two-i comparison with II is supported by just two Ibc.",
        "","No separate population has reproduced a gain. The ordinary branches have only two Ib and six Ic before phase restrictions. Keep i separate from B.",
        "","[Core and extra exposure scores](band_arms.csv) · [All contrasts and complete-pair sensitivity](band_contrasts.csv) · [Measured features](band_direct_features.csv) · [Visit indices](band_exposures.csv)"]))
    print("YSE",len(d),len(m),"comparisons")
if __name__=="__main__":run()
