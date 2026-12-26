"""Independent checks of parent splits, fixed cuts, ranked calls, costs and recorded files."""
from common7 import *
import importlib.metadata as metadata
from collections import Counter

def integrity():
    record=O/"record.json"
    check(record)
    paths=json.loads(record.read_text())["files"]
    expected={p.relative_to(R).as_posix() for p in O.iterdir() if p.is_file() and p!=record}
    assert expected=={k for k in paths if (R/k).parent==O},"Incomplete inventory"
    for p in [O/"freeze.json",*O.glob("*_lock.json"),B/"record.json"]:check(p)
    print("All recorded file digests verified",len(paths),flush=True)

def partitions(p,z):
    train=p.role.eq("crossfit")
    ext=p.role.eq("external")
    folds=pd.read_csv(O/"partitions.csv")
    assert len(folds)==25
    seen=Counter()
    for r in folds.itertuples():
        tr,te=r.training_ids.split(),r.test_ids.split()
        group=train&p.fold.eq(r.rotation)
        expected=group&p.outer.ne(r.block)
        target=(group&p.outer.eq(r.block)) if r.block<4 else (ext | (~train&p.fold.eq(r.rotation)))
        assert tr==list(p.index[expected]) and te==list(p.index[target])
        assert not set(tr)&set(te)
        assert not set(p.loc[tr,"parent"]) & set(p.loc[te,"parent"].dropna())
        for k in range(3):
            part=p.loc[tr]
            assert not set(part.parent[part.inner.eq(k)])&set(part.parent[part.inner.ne(k)])
        seen.update(te)
    assert all(seen[o]==(5 if e else 1) for o,e in ext.items())
    h=read(V/"H_oof.csv").loc[p.index[train]]
    assert h.n_unseen_models.eq(h.score.notna().astype(int)).all()
    assert h.fold.eq(p.loc[h.index,"fold"]).all()
    dense=read(V/"roles.csv").query("quality and role=='crossfit'")
    assert not set(dense.parent)&set(p.parent.dropna())
    models=json.loads((O/"models.json").read_text())
    assert len(models)==50 and len({(m["arm"],m["rotation"],m["block"]) for m in models})==50
    for m in models:
        assert set(m["columns"]).isdisjoint("oid truth branch parent subtype redshift host_id trigger".split())
        assert len(m["columns"])==len(m["centre"])==len(m["scale"])==len(m["coef"])
        assert np.all(np.isfinite(m["coef"])) and min(m["scale"])>0
    assert (z.C>=z.A).all() and (z.D<=z.B).all()
    assert (z.C-z.A<=1.50000001).all() and (z.B-z.D<=1.50000001).all()

def replay_calls(p,neg,panels,z):
    cuts=json.loads((O/"cuts.json").read_text())
    for m in "ABCD":
        for b,(i,j) in CAP.items():
            assert cuts[m][b]==sorted(z.loc[neg,m],reverse=True)[len(neg)*i//j]
    single=read(O/"single_rotation.csv")
    tab=pd.read_csv(O/"comparison.csv")
    assert len(tab)==340 and not tab.duplicated(["panel","aggregation","budget","rule","policy","model"]).any()
    for (name,agg),group in tab.groupby(["panel","aggregation"]):
        q=panels[name]
        assert q.index.is_unique and q.parent.is_unique
        s=(z if agg=="primary" else single).loc[q.index]
        y=q.truth.eq("Ibc")
        def calls(m,b,rule):
            v=s[m]
            i,j=CAP[b]
            t=cuts[m][b] if rule=="fixed" else sorted(v[~y],reverse=True)[sum(~y)*i//j]
            return v.gt(t)
        h12=calls("A","binding","rank")
        b15=calls("B","binding","rank")
        for t in group.itertuples():
            if t.budget=="native":
                h=read(V/"H_oof.csv").loc[q.index,"native"]
                d=h if t.model=="A" else h|s[t.model].gt(max(z.loc[neg,t.model]))
            else:
                h=calls("A","binding" if t.budget=="strict" else t.budget,t.rule)
                d=calls(t.model,t.budget,t.rule)
                if t.policy=="protected":d=d|h
                assert sum(h12&y&~d)==t.lost_vs_H_rank_binding and sum(b15&y&~d)==t.lost_vs_B_rank_binding
                assert t.within_budget==(t.FP<=num(sum(~y),t.budget))
            assert sum(y&d)==t.TP and sum(~y&d)==t.FP
            assert sum(y&~d&h)==t.lost and sum(y&d&~h)==t.gain
            if t.policy=="protected":assert not (h&~d).any()
            if t.TP+t.FP:
                np.testing.assert_allclose(t.precision083,ppv(t.TP/sum(y),t.FP/sum(~y)))
    ci=pd.read_csv(O/"paired_intervals.csv")
    assert len(ci)==256 and ci.draws.eq(2000).all() and ci.deltaTP_low.le(ci.deltaTP_high).all()
    assert ci.query("reference=='H_same' and model=='A' and policy=='standalone'")[["deltaTP_low","deltaTP_high"]].eq(0).all().all()
    gate=pd.read_csv(O/"gates.csv")
    assert len(gate)==48 and not gate[["advance","independent_qualified","full_target"]].any().any()
    assert gate.blind_improvement.eq("untested").all()
    assert not (gate.above12 & gate.within10 & gate.retain_H12).any()

def science():
    p,neg,panels=populations()
    z=read(O/"scores.csv")
    assert z.index.equals(p.index) and np.isfinite(z).all().all()
    np.testing.assert_array_equal(z[["A","B"]],means().loc[z.index])
    partitions(p,z)
    dev=read(O/"event_transition.csv")
    assert dev.index.equals(panels["development"].index) and len(dev)==869 and dev.parent.is_unique
    assert dev.discovery_date.count()==856 and dev.truth.eq("Ibc").sum()==45
    np.testing.assert_array_equal(dev[["H_score","candidate_score"]],z.loc[dev.index,["A","B"]])
    assert dev.transition.value_counts().to_dict()==dict(both_TP=12,candidate_only_TP=3,both_missed=30,
                   both_FP=12,candidate_only_FP=6,H_only_FP=6,both_TN=800)
    for k in ["H","candidate"]:
        assert dev[k+"_score"].rank(method="min",ascending=False).eq(dev[k+"_rank"]).all()
    detail=read(O/"alert_details.csv")
    assert set(detail.index)==set(dev.index[dev.candidate_binding&(~dev.H_binding|dev.truth.ne("Ibc"))])
    assert len(detail)==21 and len(pd.read_csv(O/"support_contrasts.csv"))==54
    votes=pd.read_csv(O/"term_by_fit.csv.gz")
    assert votes.groupby("oid").seed.nunique().eq(20).all()
    np.testing.assert_allclose(votes.groupby("oid").candidate.mean().loc[detail.index],detail.candidate_score,atol=1e-7)
    sx=read(O/"reranking.csv")
    assert sx.loc[~dev.supported,["C_offset","D_offset"]].eq(0).all().all()
    for t in pd.read_csv(O/"retention_cost.csv").itertuples():
        req=dev.H_binding if t.retain=="H12" else dev.candidate_binding
        v=z.loc[dev.index,t.model]
        y=dev.truth.eq("Ibc")
        assert sum(~y&v.ge(v[req&y].min()))==t.minimum_FP
    replay_calls(p,neg,panels,z)
    pair=pd.read_csv(O/"band_pairs.csv",float_precision="round_trip")
    assert len(pair)==1364 and pair.i_index.is_unique and pair.gr_index.is_unique
    assert pair.abs_days.le(2).all() and (pair.gr_day//10==pair.i_day//10).all()
    b=pd.read_csv(O/"band_parents.csv").set_index("parent",verify_integrity=True)
    assert len(b)==202 and b.matched.eq(pair.groupby("parent").size().reindex(b.index,fill_value=0)).all()
    no=b.matched.eq(0)
    for tag in ["extra_i","extra_gr"]:
        np.testing.assert_array_equal(b.loc[no,"core_envelope"],b.loc[no,tag+"_envelope"])
    check_replay=pd.read_csv(O/"inference_replay.csv")
    assert len(check_replay)==8 and check_replay.parents.eq(2146).all() and check_replay.same_calls.all()
    assert check_replay.max_diff.max()<1e-6
    assert len(read(O/"unscored_later.csv"))==900
    print("Parent, replay, operating point, measurement, gate and band checks passed",flush=True)

def seal_record(mode):
    assert mode in ["record","replay"]
    outputs=sorted(p for p in O.iterdir() if p.is_file())
    assert not (O/"record.json").exists()
    if mode=="replay":
        # Stage hashes include the output directory. Compare every scientific artifact byte for byte.
        def scientific(d):
            return {p.name:sha(p) for p in d.iterdir() if p.is_file() and not p.name.endswith("_lock.json") and p.name!="record.json"}
        a,b=scientific(O),scientific(W/"results")
        different=sorted(k for k in a.keys()|b.keys() if a.get(k)!=b.get(k))
        assert not different,different
        print("Reproduced",len(a),"scientific files byte for byte",flush=True)
    files=outputs+sorted(W.glob("*.py"))+sorted(W.glob("*.md"))
    obj=dict(mode=mode,python=sys.version,versions={n:metadata.version(n) for n in
        ["numpy","pandas","scipy","scikit-learn","joblib","astropy","extinction"]},
        files={p.relative_to(R).as_posix():sha(p) for p in files})
    note(json.dumps(obj,indent=2),"record.json")

if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "verify"
    if mode!="verify":
        for p in [O/"freeze.json",*O.glob("*_lock.json")]:check(p)
    science()
    if mode!="verify":seal_record(mode)
    integrity()
