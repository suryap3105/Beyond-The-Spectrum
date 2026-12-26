"""N8 scoring equations preserved verbatim through the per-rotation tensor."""
from frozen import BASE,N8,RECORD,HERE,STATE,load,sha,pd,np,insist,Path,environment,hashlib
from outcomes import P
from common8 import MODELS
from predict7 import raw_inputs,design,predictors,apply,logit
import joblib
ARMS=list("ABCD")

def rotation_cube(a,h):
    assert a.index.equals(h.index) and list(h.columns)==list(range(5))
    assert h.isna().all(axis=1).eq(h.isna().any(axis=1)).all() and np.all(h.isna()|((h>=0)&(h<=1)))
    b=BASE/"models/balanced_B"
    params={(r["rotation"],r["seed"]):r for r in load(b/"B_fits.json")}
    heads={(r["rotation"],m):r for m in "CD" for r in load(BASE/"models"/MODELS[m]/"models.json") if r["block"]==4}
    aux=np.c_[np.log1p(a.n),np.log1p(a.span),np.log1p(a.snr.clip(lower=0)),a.color.fillna(0),a.color.isna(),
              a.err.fillna(.6),a.peak_sd.fillna(20),a.pairs.fillna(0),a.r_fade.fillna(0),a.r_dm15.isna()]
    aux=np.nan_to_num(aux,nan=0,posinf=30,neginf=-30)
    ok=(a.sn3.ge(2)&a.nights.ge(2)&h.notna().all(axis=1)).values
    H=logit(h.clip(.0001,.9999)).fillna(-12).to_numpy()
    delta=np.zeros_like(H)
    for seed in range(661020,661040):
        f=joblib.load(b/f"forest_{seed}.joblib")
        assert f["seed"]==seed
        u=a[f["fields"]].to_numpy(float,copy=True)
        u[~np.isfinite(u)]=np.nan
        p=f["forest"].predict_proba(f["imputer"].transform(u))
        cc=1-p[:,0]
        v=design(cc,(p[:,2]/np.maximum(1.e-9,cc)).clip(0,1),aux)
        for k in range(5):
            m=params[k,seed]
            Z=np.c_[((v-m["mu"])/m["sd"]).clip(-4,4),np.ones(len(a))]
            delta[:,k]+=(Z@m["coef"]).clip(-3,3)*ok*.5/20
    rotations=[]
    for k in range(5):
        bscore=H[:,k]+delta[:,k]
        x=predictors(a,H[:,k],bscore)
        rotations.append(np.c_[H[:,k],bscore,apply(x,ok,heads[k,"C"]),apply(x,ok,heads[k,"D"])])
    raw=np.stack(rotations,axis=1)
    assert np.isfinite(raw).all()
    return raw

def recipe():
    rot=load(BASE/"configuration/rotations.json")
    hashes=load(BASE/"model_registry.json")
    return dict(protocol=sha(HERE/"protocol.json"),model_manifest=models_pin(),n8=RECORD,
                implementation=sha(Path(__file__)),inference=sha(N8/"inference.py"),environment=environment(),
                rotation_order=P["rotations"],weights=P["weights"],aggregation=P["aggregation"],
                scale="logit",stage="after arm offsets and clipping",abstention_floor=-12,
                models=[dict(index=r["rotation"],model=hashes["A"]["artifacts"]["models/frozen_H/"+r["model"]],
                     forecast=hashes["A"]["artifacts"]["models/frozen_H/"+r["forecast"]]) for r in rot])

def models_pin():
    return sha(BASE/"verification/sha256_manifest.txt")

def long_scores(ids,cube):
    insist(cube.shape==(len(ids),5,4) and ids.is_unique and np.isfinite(cube).all(),"Missing score or duplicate ID")
    return pd.DataFrame(dict(oid=np.repeat(ids,5),rotation=np.tile(np.arange(5),len(ids)),
                         **{k:cube[:,:,i].reshape(-1) for i,k in enumerate(ARMS)}))

def generate(meta,curves):
    a,h=raw_inputs(meta[["ebv","trigger"]],curves)
    return long_scores(a.index,rotation_cube(a,h))

def aggregate(rows,ids,contract):
    insist(contract==recipe(),"Incompatible model, rotation order, weights or score transformation")
    insist(list(rows)==["oid","rotation",*ARMS] and ids.is_unique,"Unexpected score schema")
    index=pd.MultiIndex.from_product([ids,range(5)],names=["oid","rotation"])
    table=rows.set_index(["oid","rotation"],verify_integrity=True)
    insist(len(table)==len(index) and index.isin(table.index).all(),"Need five distinct rotations per parent")
    raw=table.loc[index,ARMS].to_numpy(float).reshape(-1,5,4)
    insist(np.isfinite(raw).all(),"Missing prediction")
    chosen=[int(hashlib.sha256(("n6-review/"+o).encode()).hexdigest(),16)%5 for o in ids]
    return tuple(pd.DataFrame(z,index=ids,columns=ARMS) for z in (raw.mean(axis=1),raw[np.arange(len(ids)),chosen]))

def calibrate(frame,mean,contract):
    insist(contract==recipe() and mean.index.equals(frame.index) and frame.index.is_unique and frame.parent.is_unique,
           "Unpaired calibration")
    insist(frame.cohort.eq("calibration").all() and frame.truth.isin(["Ibc","Ia","II","other_CC"]).all(),
           "Require a fully resolved calibration-only cohort")
    neg=frame.truth.ne("Ibc")
    insist(neg.sum()>=P["minimum_calibration_negatives"] and (~neg).sum()>=P["minimum_calibration_ibc"],
           "Insufficient calibration parents")
    limits={m:{} for m in ARMS}
    evidence=[]
    for arm in ARMS:
        v=mean.loc[neg,arm]
        insist(np.isfinite(v).all(),"Missing calibration score")
        for budget,(i,j) in P["calibration_targets"].items():
            rank=(len(v)+1)*i//j
            insist(rank>=1, "Insufficient calibration rank")
            count=rank-1
            t=float(np.sort(v)[::-1][count])
            limits[arm][budget]=t
            evidence.append(dict(model=arm,budget=budget,negatives=len(v),allowance=count,
                    rank=rank,target=i/j,expected_continuous_exceedance=rank/(len(v)+1),
                    threshold=t,above=int((v>t).sum()),ties=int((v==t).sum()),
                    excluded_boundary=sorted(frame.loc[v.index[v.eq(t)],"parent"].tolist())))
    return dict(source="calibration",contract=contract,thresholds=limits,order_statistics=evidence)

def decisions(mean,single,cal):
    insist(cal["source"]=="calibration" and cal["contract"]==recipe(),"Calibration equivalence failed")
    insist(mean.index.equals(single.index) and mean.index.is_unique,"Aggregation IDs differ")
    legacy=load(STATE/"n8_snapshot.json")["original_cutoffs"]
    d={}
    for tag,z,limits in [("independent_five_rotation",mean,cal["thresholds"]),
                         ("legacy_five",mean,legacy),("legacy_single",single,legacy)]:
        for arm in ARMS:
            for b in P["budgets"]:
                t=limits[arm][b]
                insist(np.isfinite(t) and np.isfinite(z[arm]).all(),"Undefined cutoff or score")
                d[tag,b,arm]=z[arm]>t
    return pd.DataFrame(d,index=mean.index).sort_index(axis=1)
