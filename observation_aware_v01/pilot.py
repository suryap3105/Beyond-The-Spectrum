"""Development-only observational transfer study. No qualification or enrollment entry point."""
from views import ROOT, FIXED, VIEWS, digest, pd, np, support
from network import Temporal
from scipy.special import logit, expit
from scipy.spatial.distance import cdist
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from pathlib import Path
import json,sys


def load_data(folder):
    assert json.loads((folder/"design.json").read_text())=={k:digest(ROOT/k) for k in FIXED}
    d=pd.read_csv(folder/"roster.csv",dtype={"block":str})
    f=np.load(folder/"arrays.npz",allow_pickle=False)
    a=f["visits"]
    obs=[a[e.start:e.start+e.length] for e in d.itertuples()]
    assert not d.duplicated(["oid","view"]).any()
    assert d.groupby("oid").block.nunique().eq(1).all()
    return d,obs,f["draws"],f["support"]


def folds(d):
    sim=d.source.eq("simulated")
    sdss=d.survey.eq("SDSS-II")
    m=d.view.eq("matched")
    for label,train,test in [
        ("omit_2005",sdss & d.era.ne(2005),sdss & d.era.eq(2005) & sim),
        ("omit_2006",sdss & d.era.ne(2006),sdss & d.era.eq(2006) & sim),
        ("forward_2007",sdss & d.era.lt(2007),sdss & d.era.eq(2007)),
        ("omit_CSP",sdss,~sdss)]:
        donors=sorted(set(d.block[train & sim])-set(d.block[test]))
        ids=np.random.default_rng(375).permutation(donors)
        n=len(ids)//5
        assert n>=5
        masks=[d.block.isin(group) & sim & train for group in [ids[2*n:],ids[:n],ids[n:2*n]]]
        for key in ["oid","block","donor"]:
            parts=[set(d.loc[x,key]) for x in masks+[test]]
            assert len(set.union(*parts))==sum(map(len,parts))
        yield label,*masks,test


def probabilities(x,y,train):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.12,max_iter=600))
    model.fit(x[train],y[train])
    return model.predict_proba(x)[:,1],model


def calibrate(raw,y,inner):
    x=logit(np.clip(raw,1e-6,1-1e-6))
    # A nonnegative slope prevents an inverted calibration from reversing ranks.
    model=LogisticRegression(C=1.,max_iter=500).fit(x[inner,None],y[inner])
    slope=max(0.,model.coef_[0,0])
    bias=model.intercept_[0] if slope else logit(y[inner].mean())
    return expit(slope*x+bias),slope,bias


def threshold(scores,negative):
    a=np.sort(scores[negative])[::-1]
    return a[len(a)*32//1410]


def distances(x,fit):
    u=StandardScaler().fit(x[fit]).transform(x)
    dist=cdist(u,u[fit])
    radius=np.quantile(np.partition(dist[fit],1,axis=1)[:,1],.975)
    return u,dist.min(axis=1)>radius


def prioritize(prob,spread,features,reference,count):
    """Label-free diversity, training distance and uncertainty for development only."""
    if not len(reference) or not np.isfinite(features).all():
        raise ValueError("Need finite reference coverage")
    distance=cdist(features,reference).min(axis=1)
    uncertainty=(1-2*abs(prob-.5)+np.clip(2*spread,0,1))/2
    selected=[]
    for _ in range(min(len(prob),count)):
        score=.55*uncertainty+.45*distance/(1+distance)
        score[selected]=-np.inf
        k=int(score.argmax())
        selected.append(k)
        distance=np.minimum(distance,np.linalg.norm(features-features[k],axis=1))
    return selected


def run(folder,out):
    if not __debug__:raise RuntimeError("Checks required")
    d,obs,draws,coverage=load_data(folder)
    out.mkdir()
    (out/"lock.json").write_text(json.dumps({p.name:digest(p) for p in
                        [Path(__file__),folder/"arrays.npz",folder/"roster.csv",folder/"design.json"]},indent=2))
    allrows=[]; split=[]; head=[]; stress=[]; queue=[]
    matched=d.view.eq("matched")
    md=d[matched].reset_index(drop=True)
    samp=draws[md.posterior.astype(int)]
    center=samp.mean(axis=1)
    shape=np.c_[center,samp.std(axis=1)]
    y=md.subtype.isin(["Ib","Ic","Ic_BL"]).to_numpy()
    cc=~md.subtype.isin(["Ia","peculiar_Ia","WD_family"]).to_numpy()
    support=coverage[matched]
    for fold,tr,pr,cr,te in folds(d):
        print(fold,flush=True)
        a,b,c,e=[mask[matched].to_numpy() for mask in (tr,pr,cr,te)]
        for role,mask in zip(["train","probability","threshold","test"],[a,b,c,e]):
            split.extend(dict(fold=fold,role=role,oid=z.oid,donor=z.donor,host=z.block) for z in md[mask].itertuples())
        def encode(which):
            idx=d.index[which]
            sample_weight=1/d.loc[idx].groupby("oid").oid.transform("size").to_numpy()
            targets=d.loc[idx].subtype.isin(["Ib","Ic","Ic_BL"]).to_numpy()
            net=Temporal().fit([obs[i] for i in idx],targets,sample_weight)
            return net.transform([obs[i] for i in d.index[matched]]),net
        dense,initial=encode(tr & d.view.eq("dense"))
        base,baseline=probabilities(dense,y,a)
        scores={"time_dense":base,"shape_center":probabilities(center,y,a)[0],
                "shape_posterior":probabilities(shape,y,a)[0]}
        temporal,adapted=encode(tr)
        scores["time_augmented"],domain=probabilities(temporal,y,a)
        for v in VIEWS:
            sel=d[te & d.source.eq("simulated") & d.view.eq(v)]
            for method,encoder,model in [("dense",initial,baseline),("augmented",adapted,domain)]:
                predictions=model.predict_proba(encoder.transform([obs[i] for i in sel.index]))[:,1]
                stress.extend(dict(fold=fold,method=method,view=v,oid=o,score=s) for o,s in zip(sel.oid,predictions))
        # Fit the two specialists independently. Only training CC labels enter the conditional head.
        features=np.c_[temporal,shape]
        p1,first=probabilities(features,cc,a)
        p2,second=probabilities(features,y,a&cc)
        scores["specialists"]=p1*p2
        for task,prob,truth,mask in [("CC_vs_WD",p1,cc,e),("Ibc_vs_II",p2,y,e&cc)]:
            for src in md.source.unique():
                h=mask & md.source.eq(src).values
                if not h.any():continue
                head.append(dict(fold=fold,task=task,source=src,parents=int(h.sum()),positive=int(truth[h].sum()),
                            auc=roc_auc_score(truth[h],prob[h]) if len(set(truth[h]))==2 else np.nan,
                            brier=np.mean((prob[h]-truth[h])**2)))
        standardized,ood=distances(support,a)
        reasons=[]
        for j,r in enumerate(support):
            issues=[]
            if r[0]<3:issues.append("few_nights")
            if r[3]<2:issues.append("no_rise")
            if r[4]<5:issues.append("no_tail")
            if r[5]<1:issues.append("no_colour")
            if ood[j]:issues.append("support_shift")
            if not md.fit_ok[j]:issues.append("shape_fit")
            reasons.append("|".join(issues) or "supported")
        for method,raw in scores.items():
            prob,slope,bias=calibrate(raw,y,b)
            cut=threshold(prob,c&~y)
            spread=np.zeros(len(prob))
            if method=="specialists":
                # Marginal sensitivity to the fitted shape posterior at fixed temporal representation.
                idx=np.flatnonzero(e)
                u=np.c_[np.repeat(temporal[idx],64,axis=0),samp[idx].reshape(-1,10),
                        np.repeat(shape[idx,10:],64,axis=0)]
                drawp=first.predict_proba(u)[:,1]*second.predict_proba(u)[:,1]
                spread[idx]=expit(slope*logit(np.clip(drawp,1.e-6,1-1.e-6))+bias).reshape(-1,64).std(axis=1)
                pool=idx[md.source.iloc[idx].eq("simulated").values]
                order=prioritize(prob[pool],spread[pool],standardized[pool],standardized[a],8)
                queue.extend(dict(fold=fold,priority=k+1,oid=md.oid.iloc[pool[i]],simulation_only=True)
                             for k,i in enumerate(order))
            for j in np.flatnonzero(e):
                row=md.iloc[j]
                allrows.append(dict(fold=fold,source=row.source,oid=row.oid,donor=row.donor,subtype=row.subtype,
                                  method=method,truth=int(y[j]),prob=prob[j],uncalibrated=raw[j],cut=cut,
                                  negative_calibration=int((c&~y).sum()),call=int(prob[j]>cut),
                                  p_cc=p1[j] if method=="specialists" else np.nan,
                                  p_ibc_given_cc=p2[j] if method=="specialists" else np.nan,
                                  shape_sd=spread[j] if method=="specialists" else np.nan,
                                  abstain=int(reasons[j]!="supported"),evidence=reasons[j],ood=int(ood[j])))
    frame=pd.DataFrame(allrows)
    for name,obj in [("predictions",frame),("splits",split),("specialists",head),("stress",stress),("queue",queue)]:
        pd.DataFrame(obj).to_csv(out/(name+".csv"),index=False)
    pd.DataFrame(support,columns="nights span gap rise tail colour_pairs max_snr peak_mag survey_code".split()).assign(
        oid=md.oid,survey=md.survey,era=md.era,fit_ok=md.fit_ok).to_csv(out/"coverage.csv",index=False)
    groups=[]
    for (fold,src),panel in frame.groupby(["fold","source"]):
        ref=panel[panel.method=="time_dense"].set_index("oid").call
        for method,part in panel.groupby("method"):
            g=part.set_index("oid")
            positive=g.truth.eq(1)
            calls=g.call.eq(1)
            gains=calls & ref.loc[g.index].eq(0)
            losses=~calls & ref.loc[g.index].eq(1)
            groups.append(dict(fold=fold,source=src,method=method,positive=positive.sum(),negative=(~positive).sum(),
                        TP=(calls&positive).sum(),FP=(calls&~positive).sum(),gained=(gains&positive).sum(),
                        lost=(losses&positive).sum(),Ib=(calls&g.subtype.eq("Ib")).sum(),Ic=(calls&g.subtype.eq("Ic")).sum(),
                        abstain=g.abstain.sum(),raw_FP_abstained=(calls&~positive&g.abstain.eq(1)).sum(),
                        brier=((g.prob-g.truth)**2).mean(),within_budget=(calls&~positive).sum()<=(~positive).sum()*32//1410))
    pd.DataFrame(groups).to_csv(out/"metrics.csv",index=False)
    p=pd.DataFrame(stress).pivot(index=["fold","method","oid"],columns="view",values="score")
    differences=p.sub(p.dense,axis=0).abs()
    differences.groupby(level=["fold","method"]).mean().to_csv(out/"mean_absolute_drift.csv")
    print("Predictions",len(frame),"groups",len(groups))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
