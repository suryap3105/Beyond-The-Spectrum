"""Check physical-parent chronology, numerical invariants, raw input replay and immutable inputs."""
import gzip
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from predict_ztf_v99 import classify
from v98_curves import frame,detections,qualify
from v99_fusion import raw_physics
from v99_photometry import reference_visits,observed,perturb
from v99_calibration import corrected
from v99_frontier import decisions
from v99_heads import weights,Data
from v99_protocol import ROOT,CACHE,V98,CACHE98,CL,csv,save_json,sha
from v99_reconcile import reconcile
from v99_study import data,infer
from v99_temporal_split import schedule,available_inner
from report_ztf_v99 import lock,boot_values,measure

def require(ok,message):
    if not ok:raise AssertionError(message)
def run():
    seal=lock();D=data();h=D.h;blocks=schedule(h)
    for b in blocks:
        require(h.iloc[b["extra"]].available_mjd.le(b["train_end"]).all(),"late subtype supplement")
        earlier=set();end=-np.inf
        for role in ["train","cal","threshold","test"]:
            q=h.iloc[b[role]]
            require(not earlier.intersection(q.parent),"parent overlap");earlier.update(q.parent)
            if len(q):require(end<q.available_mjd.min(),"date overlap");end=q.available_mjd.max()
        if b["fold"]>=4:
            for i in available_inner(blocks,b["fold"]):
                require(blocks[i]["test_end"]<=b["train_end"]+1e-8,"nested leakage")
    red=pd.read_csv(ROOT/"chronology/arm_forecasts.csv.gz").query("stage.str.startswith('redshift_')",engine="python")
    for k,t in red.groupby("fold"):
        groups=list(t.groupby("stage"));expected=set(groups[0][1].parent)
        require(len(groups)==5 and all(set(x.parent)==expected for _,x in groups),"unmatched z controls")
    y=np.array([0,0,0,1,1,2]);base=weights(y,.5)
    for k in [1,12,128]:require(np.allclose(weights(y,.5,k).reshape(-1,k).sum(1),base),"parent weights")
    p=np.array([[.05,.85,.10],[.2,.3,.5]])
    require(np.allclose(reconcile(p,np.ones((2,2)),[0,0]),p),"boundary zero point")
    require(np.allclose(softmax(corrected(p,np.ones(3)/3,np.ones(3)/3),axis=1),p),"effective prior identity")
    # Matched redshift-invariant representation when host redshifts alone are shuffled.
    valid=np.flatnonzero(h.Q_D&h.redshift.gt(0))[:10]
    bank={k:v[valid] if isinstance(v,np.ndarray) else v for k,v in D.bank.items()}
    sub=h.iloc[valid].copy();one=Data(sub,bank,D.post[valid],D.meta[valid]).representation("none")
    two=Data(sub.assign(redshift=sub.redshift.values[::-1]),bank,D.post[valid],D.meta[valid]).representation("none")
    require(np.array_equal(one["F2"],two["F2"],equal_nan=True),"hidden z channel")
    f=pd.read_csv(ROOT/"sealed/future.csv.gz",float_precision="round_trip").set_index("object_id")
    cp=joblib.load(ROOT/"deployment/model.joblib")
    for model in cp["model"].models.values():
        require((0 in model.boundaries)==cp["model"].recipe.ia and (1 in model.boundaries)==cp["model"].recipe.ii,"rejected boundary retained weight")
    exact=np.array([[60000.,0.,-3.,0.]])
    require(np.all(perturb(observed(exact),np.random.default_rng(11),20)==-3.),"signed scientific flux")
    for key in ["DB","IB","UB"]:
        lo=D.bank[key][:,::2];hi=D.bank[key][:,1::2];valid=~np.isnan(lo)&~np.isnan(hi)
        require((lo[valid]<=hi[valid]).all(),"invalid censoring bounds")
    require(np.allclose(softmax(corrected(p,[.3,.2,.5],[.7,.2,.1]),axis=1).sum(1),1.),"invalid prior normalization")
    absent=sub.iloc[:1].assign(Q_D=False,Q_U=True,forced=0)
    probe=Data(absent,{k:x[:1] if isinstance(x,np.ndarray) else x for k,x in bank.items()},np.full_like(D.post[:1],np.nan),D.meta[:1])
    require(cp["model"].predict(probe,np.array([0]))[2][0]=="abstain","Q_U alone triggered inference")
    if "physical" in cp["model"].models:
        probe.h=probe.h.assign(Q_D=True)
        require(cp["model"].predict(probe,np.array([0]))[2][0]=="physical","posterior failure did not route")
    ix=h.index.get_indexer(f.index);prob,action,route=infer(cp["model"],D,ix,cp["cal"],cp["threshold"])
    err=np.max(np.abs(f[CL]-prob).values)
    require(err<1e-10 and np.array_equal(route,f.route) and np.array_equal(np.array([*CL,"abstain"])[action],f.decision),"checkpoint replay")
    require(np.allclose(f[CL].sum(axis=1),1.) and (f.S_m==(f.route!="abstain")).all(),"support or normalization")
    require(not (f.S_m & ~f.Q_U).any() and not (f.S_m & ~(f.redshift>0)).any(),"known-z support")
    verify_ids=f.assign(z=f.redshift.gt(0)).groupby(["route","Q_D","Q_U","z"],sort=True).head(3).index
    verify_ids=verify_ids.union(f[f.S_m].index[:10])
    visits=[];hosts=h.loc[verify_ids].copy()
    for i,r in hosts.iterrows():
        raw=json.loads(gzip.decompress((CACHE98/"alerts"/(i+".json.gz")).read_bytes()))
        visits.append(frame(detections(raw,r.ra,r.dec)).assign(object_id=i))
    force=pd.read_csv(V98/"acquisition/accepted_visits.csv.gz")
    force=force[force.oid.isin(hosts.index)]
    visits=pd.concat(visits)
    from v98_curves import array
    oid=hosts[hosts.Q_D&hosts.redshift.gt(0)].index[0];j=h.index.get_loc(oid)
    d,_=qualify(array(visits[visits.object_id.eq(oid)]))
    raw=raw_physics(oid,hosts.loc[oid],d,reference_visits(force[force.oid.eq(oid)],d),D.bank["legacy_columns"])
    for name,x in raw.items():
        expected=D.bank[name][j]
        require(x.shape==expected.shape and np.allclose(x,expected,equal_nan=True,rtol=2e-5,atol=2e-5),"raw feature schema "+name)
    inputs=hosts[["parent","redshift","MWEBV","ra","dec"]]
    csv(inputs.reset_index(),"verification/replay_hosts.csv")
    csv(visits,"verification/replay_detections.csv.gz")
    csv(force,"verification/replay_forced.csv.gz")
    result=classify(visits,inputs,force).set_index("object_id")
    expected=f.loc[result.index]
    dif=np.abs(result[CL]-expected[CL]).max(axis=1)
    df=pd.DataFrame(dict(object_id=result.index,route=result.route,Q_D=result.Q_D,Q_U=result.Q_U,decision=result.decision,
        max_delta=dif,decision_match=result.decision.eq(expected.decision),support_match=result.S_m.eq(expected.S_m)))
    csv(df.reset_index(drop=True),"verification/raw_input.csv")
    require(dif.max()<2e-6 and df.decision_match.all() and df.support_match.all() and np.array_equal(result.route,expected.route),"raw forecast mismatch")
    t=pd.read_csv(ROOT/"chronology/selected.csv.gz");m=measure(t)
    check=boot_values(t,np.ones((1,len(t)),int))[0]
    require(np.allclose(check,[m[k] for k in ["AP","low","balanced_loss","log_loss","macro_F1","accuracy"]]),"bootstrap point estimator")
    for path,v in json.loads((ROOT/"lineage/raw_sha256.json").read_text()).items():require(sha(path)==v,"raw digest mismatch")
    require(sha(V98/"forecast_sha256.json")==json.loads((ROOT/"protocol/design.json").read_text())["frozen_v98_seal"],"frozen V9.8 changed")
    require(set(h[h["sample"].eq("future")].index).isdisjoint(h.index[cp["model"].train]),"future in training")
    require(sha(ROOT/"deployment/model.joblib")==json.loads((ROOT/"deployment/identity.json").read_text())["model_sha256"],"model identity")
    require(pd.read_csv(ROOT/"sealed/prospective.csv.gz").columns.intersection(["truth","subtype","type"]).empty,"prospective truth")
    save_json("verification/v99.json",dict(seal_sha256=seal,chronological_blocks=len(blocks),redshift_controls=5,reference_covariance=json.loads((ROOT/"verification/physics.json").read_text()),
        zero_boundary_identity=True,equal_prior_identity=True,posterior_parent_weight_counts=[1,12,128],bootstrap_point_verified=True,no_z_invariance=True,
        signed_flux_preserved=True,all_interval_bounds_ordered=True,training_and_raw_feature_tensors=list(raw),unsupported_union_abstains=True,
        rejected_boundaries_absent=True,supplement_dates_checked=True,
        checkpoint_rows=len(f),checkpoint_max_error=err,raw_parents=len(result),raw_max_error=float(dif.max()),raw_decisions_matched=int(df.decision_match.sum()),
        historical_replays=["reproduction/protected_history.json","reproduction/v97.json","reproduction/replay.json"]))
if __name__=="__main__":run()
