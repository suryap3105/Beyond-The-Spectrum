"""End-to-end consistency checks independent of the registered operating calculations."""
from common8 import *
import importlib.metadata as meta
def checks():
    verify(load(OUT/"analysis_lock.json"))
    verify(load(OUT/"protocol_lock.json"))
    q=panels()
    assert len(pd.read_csv(OUT/"event_registry.csv"))==0
    blue=load(OUT/"qualification_reserve_manifest.json")
    assert blue["earliest_start_mjd"]==61833 and sum(blue["branch_minimum"].values())==100
    assert blue["minimum_negatives"]==2200 and not blue["blind_opened"]
    assert blue["thresholds"]==cuts()==load(S/"cuts.json")
    assert not pd.read_csv(OUT/"followup_completeness.csv").enrolled.sum()
    assert not pd.read_csv(OUT/"subtype_coverage_dashboard.csv").verified_mature.sum()
    health=pd.read_csv(OUT/"raw_replay.csv")
    assert len(health)==8 and health.n.eq(2146).all() and health.changed_calls.eq(0).all()
    z=scores()
    single=scores(True)
    for arm in "ABCD":
        f=BASE/"predictions"/(("H" if arm=="A" else arm)+"_predictions.csv")
        vals=read(f)
        np.testing.assert_array_equal(vals.score,z[arm])
        np.testing.assert_array_equal(vals.single_rotation.loc[single.index],single[arm])
    prior=read(OUT/"prior_ztf_provenance.csv.gz")
    assert len(prior)==6723 and prior.parent.is_unique and prior.n.eq(prior.g+prior.r).all()
    assert not prior.eligible.any() and not prior.past90.any() and not prior.duplicate_rows.sum()
    assert set(prior.index)==set(read(V/"roles.csv").index)|set(q["enriched"].index)|set(read(T/"outcomes.csv").index)
    survey=pd.read_csv(OUT/"prior_survey_provenance.csv.gz",dtype={"oid":str,"alias":str,"host":str},low_memory=False)
    assert len(survey)==32998 and not survey.duplicated(["source","oid"]).any()
    assert not survey.qualification.any()
    hist=pd.read_csv(OUT/"historical_coverage.csv").set_index("cohort")
    assert hist.loc["type_selected_additions",["Ib","Ic"]].to_list()==[14,27]
    assert hist.loc["chronological",["Ib","Ic"]].sum()==0 and hist.qualification.sum()==0
    ops=pd.read_csv(OUT/"operating_points.csv")
    n7=pd.read_csv(S/"comparison.csv").query("rule=='fixed' and policy=='standalone'")
    n7.aggregation=n7.aggregation.replace("one_rotation","single")
    keys=["panel","aggregation","model","budget"]
    pair=ops.merge(n7,on=keys,validate="one_to_one",suffixes=("_now","_old"))
    assert len(pair)==len(ops)==84
    for col in ["TP","FP","allowed","within_budget"]:
        if col=="within_budget":assert pair.within_budget.eq(pair.within_cap).all()
        else:assert pair[col+"_now"].eq(pair[col+"_old"]).all()
    same=pair.budget.ne("strict")
    for col in ["lost","gain"]:
        assert pair.loc[same,col+"_now"].eq(pair.loc[same,col+"_old"]).all()
    moves=pd.read_csv(OUT/"paired_transitions.csv.gz")
    assert not moves.duplicated(keys+["oid"]).any()
    for ident,d in moves.groupby(keys):
        panel,agg,m,b=ident
        frame=q[panel]
        x=(z if agg=="primary" else single).loc[frame.index]
        assert set(frame.index)==set(d.oid)
        r=d.set_index("oid").loc[frame.index]
        assert r.H_call.eq(x.A>cuts()["A"][b]).all() and r.model_call.eq(x[m]>cuts()[m][b]).all()
        assert r.parent.is_unique
    st=pd.read_csv(OUT/"subtype_transfer.csv")
    assert st.query("panel=='chronological' and subtype in ['Ib','Ic','ordinary']")[["AP","TP"]].isna().all().all()
    strata=pd.read_csv(OUT/"stratified_transfer.csv")
    assert strata.query("stratum=='multiband_with_i'").n.eq(0).all()
    assert len(strata)+len(st)==3136
    full=st[st.subtype.eq("all")].merge(ops.query("budget=='binding'"),on=keys[:3],validate="one_to_one")
    assert full.TP_x.eq(full.TP_y).all()
    inner=pd.read_csv(OUT/"inner_channels.csv")
    roles=read(B/"partitions.csv")
    for t in inner.itertuples():
        train=roles[roles.role.eq("crossfit")&roles.fold.eq(t.rotation)&roles.outer.ne(t.block)]
        valid=train[train.inner.eq(t.inner)]
        assert set(t.test_parents.split())==set(valid.parent) and t.train_n==len(train)-len(valid)
    assert len(inner)==180
    vals=read(OUT/"channel_scores.csv.gz")
    np.testing.assert_array_equal(vals[["H","B"]],z[["A","B"]])
    assert ((vals.B_gate-vals.H).abs()<=(vals.B-vals.H).abs()+1e-7).all()
    ranks=pd.read_csv(OUT/"paired_rank_sensitivity.csv")
    r=ranks.query("panel=='development' and model=='B' and reference=='H'").iloc[0]
    assert (r.rank_TP,r.deltaTP)==(15,3)
    arms=pd.read_csv(OUT/"band_arms.csv").set_index("parent")
    assert len(arms)==202 and arms.index.is_unique and arms.both_phases.sum()==143
    assert arms.i2_n.le(2).all() and arms.gr2_n.equals(arms.i2_n) and arms.gr1_n.equals(arms.i1_n)
    matches=pd.read_csv(S/"band_pairs.csv")
    selected=pd.read_csv(OUT/"band_exposures.csv")
    assert not selected.duplicated(["parent","arm","exposure_index"]).any()
    assert set(selected.exposure_index)<=set(matches.i_index)|set(matches.gr_index)
    assert selected.day.between(-1e-6,90).all()
    assert selected[selected.arm.str.startswith("early")].day.lt(20).all()
    assert selected[selected.arm.str.startswith("late")].day.ge(20).all()
    for code in ["i1","gr1","i2","gr2"]:
        counts=selected[selected.arm==code].groupby("parent").size().reindex(arms.index,fill_value=0)
        assert counts.eq(arms[code+"_n"]).all()
    features=pd.read_csv(OUT/"band_direct_features.csv")
    assert features.query("measurement=='two' and feature=='i_bend'")[["positive","negative"]].sum().sum()==0
    band=pd.read_csv(OUT/"band_contrasts.csv")
    assert len(band)==102
    assert len(pd.read_csv(OUT/"band_colour_evolution.csv"))==14
    print("Verified 84 fixed operating points, 3,136 subgroup rows, 180 nested checks, 102 matched contrasts",flush=True)
def inventory():
    return digests([p for p in OUT.rglob("*") if p.is_file() and p!=OUT/"record.json"],OUT)
def source_code():
    return digests([*W.glob("*.py"),W/"design.md",W/"event_acquisition_protocol.md",W/"baseline.sha256"])
def finish(mode):
    checks()
    if mode=="verify":
        baseline_check(full=True)
        assert sha(OUT/"record.json")==(W/"record.sha256").read_text().strip()
        rec=load(OUT/"record.json")
        assert rec["files"]==inventory() and rec["code"]==source_code()
        print("Verified N8 record, baseline and upstream sources",flush=True)
        return
    baseline_check()
    files=inventory()
    previous=W/"verification_history/record.json"
    if previous.is_file() and mode=="record":
        assert sha(previous)==(previous.parent/"record.sha256").read_text().strip()
        before=load(previous)
        assert before["files"]==files
        assert before["code"]["v10_n8/verify.py"]==sha(previous.parent/"verify.py")
        assert {k for k,h in source_code().items() if before["code"].get(k)!=h}=={"v10_n8/verify.py"}
    if mode=="replay":
        ref=load(W/"results/record.json")
        assert ref["code"]==source_code()
        diff=[k for k in set(files)|set(ref["files"]) if k!="protocol_lock.json" and files.get(k)!=ref["files"].get(k)]
        assert not diff,diff
        print("Replay matched",len(files)-1,"artifacts")
    dump(OUT/"record.json",dict(mode=mode,files=files,code=source_code(),python=sys.version,
          environment={n:meta.version(n) for n in ["pandas","numpy","scipy","scikit-learn","joblib","astropy"]}))
    if mode=="record":write(W/"record.sha256",sha(OUT/"record.json"))
    print("Study record",sha(OUT/"record.json"))
if __name__=="__main__":finish(sys.argv[1])
