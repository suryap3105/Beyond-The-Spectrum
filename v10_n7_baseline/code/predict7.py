"""Frozen terminal prediction from quality-screened ZTF visits, with no target labels."""
from common7 import *
from model7 import predictors, apply
from offsets7 import design
from observability5 import common as dense_fields, model as forest
import importlib.util

def path_inputs():
    paths=[T/"nuisance.csv",T/"roster.csv",T/"visits.csv.gz",R/"v10_n4/gp4.py",
           R/"v10_n4/passbands4.py",R/"v10_n5/history5.py",R/"v101_102j/base_j.py",
           R/"v101_102a/features_a.py",R/"v101_102h/timing_h.py",R/"paper_diagnostics/graph_study/common.py",
           *sorted((R/"v10_nppp/sources").rglob("*.csv.gz"))]
    for k in range(5):
        paths.extend([R/f"v104c/results/models/fit{k:02d}.joblib",R/f"v104c/results/forecasts/fold{k:02d}.npz"])
    return paths

def raw_inputs(meta,curves):
    from gp4 import grid,curve
    # Two legacy packages use a top-level "models". Leave the QML imports
    # bound inside light.py and let the H chain resolve its own v10/models.py.
    if "models" in sys.modules and Path(sys.modules["models"].__file__).parent==R/"v10_qml":
        del sys.modules["models"]
    sys.path.insert(0,str(R/"v101_102j"))
    from base_j import G,F,TH,MAIN,B as policy
    spec=importlib.util.spec_from_file_location("repaired",R/"v10_n6_review/features.py")
    repair=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repair)
    nuisance=pd.read_csv(T/"nuisance.csv")
    shifts=nuisance[list(map(str,grid))].to_numpy()
    feats=[];vec=[];ids=[]
    assert set(meta.index)==set(curves) and meta.index.is_unique
    for oid,r in meta.iterrows():
        d=np.asarray(curves[oid],float)
        assert len(d) and d.shape[1]==4 and np.isfinite(d).all()
        assert np.isin(d[:,1],[0,1]).all() and (d[:,3]>0).all() and np.all(d[:,2]>=3*d[:,3])
        assert np.all(np.diff(d[:,0])>=0) and abs(d[0,0]-r.trigger)<1e-6
        assert d[-1,0]-d[0,0]<=90 and 0<=r.ebv<=1
        sel=TH.choose(np.c_[d,np.zeros(len(d))],np.full(len(d),30.),MAIN)[0]
        if policy.usable(d[sel]):
            vec.append(G.vec(d[sel],np.empty((0,3)),r.ebv)[0])
            ids.append(oid)
        row=curve(oid,d,r.ebv,nuisance.z.values,shifts)
        _,corrected,_=repair.declines(d)
        for key in repair.FEATURES:
            row[key]=corrected.get(key,np.nan)
        feats.append(row)
    a=pd.DataFrame(feats).set_index("oid")
    needed=list(dict.fromkeys(dense_fields+"rate dc_rate peak_sd".split()))
    a=a.reindex(columns=needed)
    h=pd.DataFrame(np.nan,index=meta.index,columns=range(5))
    if ids:
        X=np.array(vec)
        for k in range(5):
            pred,_=F.frozen(X,k)
            h.loc[ids,k]=pred(X)[:,2]
    return a,h

def dense_scores(a):
    # Reconstruct the exact 20 archived forest draws on the original dense parents.
    roles=read(V/"roles.csv")
    dense=roles.loc[roles.quality&roles.role.eq("crossfit")]
    assert not set(a.index)&set(dense.index)
    train=read(B/"static_inputs.csv.gz").loc[dense.index,dense_fields]
    pool=pd.concat([train,a[dense_fields]])
    y=np.r_[dense.y.to_numpy(),np.full(len(a),-1)]
    te=np.arange(len(train),len(pool))
    draws=pd.read_csv(B/"sample_indices.csv.gz").set_index("seed")
    assert draws.shape==(20,len(train))
    for seed,row in draws.iterrows():
        np.testing.assert_array_equal(row.values,np.random.default_rng(seed).choice(len(train),len(train)))
        probs=forest(pool,y,row.values,te,seed=int(seed),trees=80)
        cc=1-probs[:,0]
        env=(probs[:,2]/np.maximum(1e-9,cc)).clip(0,1)
        yield int(seed),cc,env

def predict(a,h):
    assert h.index.equals(a.index) and list(h.columns)==list(range(5))
    assert h.isna().all(axis=1).eq(h.isna().any(axis=1)).all()
    assert np.all(h.isna()|((h>=0)&(h<=1)))
    aux=np.c_[np.log1p(a.n),np.log1p(a.span),np.log1p(a.snr.clip(lower=0)),a.color.fillna(0),
              a.color.isna(),a.err.fillna(.6),a.peak_sd.fillna(20),a.pairs.fillna(0),a.r_fade.fillna(0),a.r_dm15.isna()]
    aux=np.nan_to_num(aux,nan=0,posinf=30,neginf=-30)
    param={(m["seed"],m["rotation"]):m for m in json.loads((O/"B_fits.json").read_text())}
    heads={(m["rotation"],m["arm"]):m for m in json.loads((O/"models.json").read_text()) if m["block"]==4}
    ok=(a.sn3.ge(2)&a.nights.ge(2)&h.notna().all(axis=1)).to_numpy()
    A=logit(h.clip(.0001,.9999)).fillna(-12).to_numpy()
    adj=np.zeros_like(A)
    for seed,cc,env in dense_scores(a):
        v=design(cc,env,aux)
        for k in range(5):
            m=param[seed,k]
            z=np.c_[((v-m["mu"])/m["sd"]).clip(-4,4),np.ones(len(a))]
            adj[:,k]+=(z@m["coef"]).clip(-3,3)*ok*.5/20
    Bscore=A+adj
    arr=[]
    for k in range(5):
        x=predictors(a,A[:,k],Bscore[:,k])
        arr.append(np.c_[A[:,k],Bscore[:,k],apply(x,ok,heads[k,"C"]),apply(x,ok,heads[k,"D"])])
    scores=np.stack(arr,axis=1)
    assert np.isfinite(scores).all()
    rotation=[int(hashlib.sha256(("n6-review/"+o).encode()).hexdigest(),16)%5 for o in a.index]
    def frame(v):return pd.DataFrame(v,index=a.index,columns=list("ABCD"))
    return frame(scores.mean(1)),frame(scores[np.arange(len(a)),rotation])

def replay():
    check(O/"prediction_lock.json")
    check(O/"band_lock.json")
    from history5 import raw
    from lib4 import cohort
    hist,old=raw()
    later,recent=cohort()
    roster=pd.concat([old[["ebv","trigger"]],later[["ebv","trigger"]]])
    a,h=raw_inputs(roster,{**hist,**recent})
    ref=pd.concat([pd.read_csv(V/"historical_H.csv.gz"),pd.read_csv(T/"H_external.csv.gz")])
    ref=ref.pivot(index="oid",columns="rotation",values="Ibc").loc[a.index]
    np.testing.assert_allclose(h.values,ref.values,atol=1e-8,equal_nan=True)
    print("Reconstructed all H rotations",len(a),flush=True)
    x=features().loc[a.index,a.columns]
    for k in a:
        np.testing.assert_allclose(a[k],x[k],atol=5e-6,rtol=1e-6,equal_nan=True,err_msg=k)
    cuts=json.loads((O/"cuts.json").read_text())
    rows=[]
    for mode,pred,file in zip(["mean","single"],predict(a,h),["scores.csv","single_rotation.csv"]):
        ref=read(O/file).loc[a.index]
        for arm in "ABCD":
            err=(pred[arm]-ref[arm]).abs()
            same=all((pred[arm]>t).equals(ref[arm]>t) for t in cuts[arm].values())
            rows.append(dict(aggregation=mode,model=arm,parents=len(err),max_diff=err.max(),same_calls=same))
            print(rows[-1],flush=True)
            assert same and err.max()<1e-6
    save(rows,"inference_replay.csv")
    seal("inference_lock",[W/"predict7.py",O/"inference_replay.csv",O/"band_lock.json",*path_inputs()])

if __name__=="__main__":replay()
