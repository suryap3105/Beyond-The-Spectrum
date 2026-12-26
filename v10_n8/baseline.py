"""Create the exact N7 registry once. No model selection and no new labels."""
from common8 import *
import joblib,importlib.metadata as meta,uuid
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer

def sources():
    locks=[*F.glob("*seal.json"),S/"record.json",S/"freeze.json",*S.glob("*_lock.json"),
           B/"record.json",B/"prescore.json",B/"fit_protocol.json",A/"baseline.json",A.parent/"record.json"]
    refs=digests(locks)
    for p in locks:
        d=load(p)
        for k,v in d.get("sha256",d.get("files",d)).items():
            assert refs.setdefault(k,v)==v,k
    verify(refs)
    return refs

def materialize_forests(dst,roles,p):
    # Restore only the frozen dense estimator, with archived samples and seeds.
    from offsets7 import design
    from observability5 import common
    dense=roles.query("quality and role=='crossfit'")
    x=read(B/"static_inputs.csv.gz")[common]
    a=x.loc[dense.index].to_numpy(float)
    u=x.loc[p.index].to_numpy(float)
    a[~np.isfinite(a)]=np.nan
    u[~np.isfinite(u)]=np.nan
    draws=pd.read_csv(B/"sample_indices.csv.gz").set_index("seed")
    ref=pd.read_csv(B/"scores.csv.gz",usecols=["oid","seed","CC_raw","env_raw"])
    errors=[]
    for seed,row in draws.iterrows():
        ix=row.to_numpy()
        np.testing.assert_array_equal(ix,np.random.default_rng(seed).choice(len(dense),len(dense)))
        imp=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True).fit(a[ix])
        model=ExtraTreesClassifier(n_estimators=80,max_features=.65,min_samples_leaf=4,class_weight="balanced",random_state=seed,n_jobs=1)
        model.fit(imp.transform(a[ix]),dense.y.values[ix])
        path=dst/f"forest_{seed}.joblib"
        joblib.dump(dict(fields=common,imputer=imp,forest=model,seed=seed),path,compress=3)
        item=joblib.load(path)
        prob=item["forest"].predict_proba(item["imputer"].transform(u))
        cc=1-prob[:,0]
        env=(prob[:,2]/np.maximum(1e-9,cc)).clip(0,1)
        old=ref[ref.seed.eq(seed)].set_index("oid").loc[p.index]
        e=np.max(abs(np.c_[cc,env]-old[["CC_raw","env_raw"]].values))
        assert e<1e-8,(seed,e)
        errors.append(dict(seed=seed,parents=len(old),max_abs_error=e))
    assert len(errors)==20
    return errors,common

def build(out):
    refs=sources()
    print("Validated historical source digests",len(refs),flush=True)
    dump(out/"verification/source_hashes.json",refs)
    role=read(V/"roles.csv")
    ids=np.load(R/"v102c/results/features.npz")["ids"][:len(role)]
    assert np.array_equal(ids,role.index)
    p,neg,pan=populations()
    roots={m:out/"models"/v for m,v in MODELS.items()}
    for path in roots.values():path.mkdir(parents=True)
    reg={};rs=[]
    member=role.copy()
    for k in range(5):
        model=F/f"models/fit{k:02d}.joblib"
        forecast=F/f"forecasts/fold{k:02d}.npz"
        data=np.load(forecast)
        split=np.load(R/f"v103c/results/scores/pool{k:02d}.npz")
        group=joblib.load(model)
        np.testing.assert_array_equal(group["groups"][0],split["train"])
        for field,idfield in [("ca","cal"),("th","cut"),("ix","test")]:
            np.testing.assert_array_equal(data[field],split[idfield])
        col=f"H{k}"
        member[col]="unused"
        for name in ["train","cal","cut","test"]:
            ix=ids[split[name]]
            assert member.loc[ix,col].eq("unused").all()
            member.loc[ix,col]=name
        assert member.loc[member.fold.eq(k),col].eq("test").all()
        for path in [model,forecast]:copy(path,roots["A"]/path.name)
        rs.append(dict(rotation=k,seed=int(group["seed"]),model=model.name,forecast=forecast.name,
            head="conditional",training=len(split["train"]),test=len(split["test"]),
            native_cut=float(np.load(R/"v101_102j/frozen.npz")[f"cut{k}"])))
    copy(R/"v101_102j/frozen.npz",roots["A"]/"native.npz")
    for name in ["B_fits.json","partitions.csv"]:copy(S/name,roots["B"]/name)
    for name in ["sample_indices.csv.gz","residual_inputs.csv.gz","static_inputs.csv.gz","partitions.csv","external_rotations.csv"]:
        copy(B/name,roots["B"]/("N6_"+name))
    for m in "CD":
        subset=[row for row in load(S/"models.json") if row["arm"]==m]
        assert len(subset)==25
        dump(roots[m]/"models.json",subset)
    csv(out/"data/training_manifest.csv",member.join(p[["outer","inner"]]).reset_index())
    for key in ("development","chronological"):
        csv(out/f"data/{key}_manifest.csv",pan[key].reset_index())
    copy(S/"cuts.json",out/"configuration/thresholds.json")
    dump(out/"configuration/rotations.json",rs)
    dump(out/"configuration/aggregation.json",dict(development="one held-out H rotation, four outer blocks and three inner folds",
        replication="five per-rotation scores averaged after computing offsets, original one-rotation cut negatives",
        sensitivity="integer SHA256(n6-review/ + oid) modulo five",B="20 fixed fits, each half of the balanced sum clipped to [-3,3]",
        comparison="score strictly above first excluded negative",negative_cut_parents=len(neg),budget=CAP,prevalence=.083))
    for name in ["scores.csv","single_rotation.csv","event_transition.csv","inference_replay.csv"]:
        copy(S/name,out/"predictions"/name)
    errors,fields=materialize_forests(roots["B"],role,p)
    csv(out/"verification/forest_reproduction.csv",errors)
    from offsets7 import cols
    dump(out/"configuration/feature_schema.json",dict(version="N6 repair 2086c4d6835645e78ff9c12e5cdc126b + N7 reviewed",
        dense_fields=fields,B_terms=cols,CD_fields=load(S/"models.json")[0]["columns"],
        missing=dict(H="floor -12 if unavailable",dense="training median plus missing indicators",
            B="legacy defaults colour 0, error 0.6, phase SD 20, pairs and fade 0, explicit missing colour and dm15",
            CD="missing standardized terms contribute zero, availability flags retained"),
        support="2 nights, 2 detections >=3 sigma, available H. Same-band decline bracket <=8 days, right endpoint <=4 days late."))
    scores=read(S/"scores.csv")
    one=read(S/"single_rotation.csv")
    ids=pd.concat([role.parent,pan["enriched"].parent,read(T/"outcomes.csv").parent])
    assert ids.index.is_unique and len(scores)==3611
    for arm in MODELS:
        label="H" if arm=="A" else arm
        table=p[["role","fold"]].copy()
        table["parent"]=ids.loc[p.index]
        table["score"]=scores[arm]
        table["single_rotation"]=one[arm]
        for b,t in load(S/"cuts.json")[arm].items():
            assert t==threshold(scores.loc[neg,arm].values,b)
            table["fixed_"+b]=table.score>t
        csv(out/f"predictions/{label}_predictions.csv",table.reset_index())
        reg[arm]=dict(name=MODELS[arm],role={"A":"permanent_reference","B":"primary_development","C":"diagnostic_only","D":"diagnostic_only"}[arm],
            predictions=f"predictions/{label}_predictions.csv",artifacts=digests(roots[arm].iterdir(),out))
    dump(out/"model_registry.json",reg)
    for f in list(N.glob("*.py"))+[N/"protocol.md",N/"reserve.md"]:
        copy(f,out/"code"/f.name)
    dump(out/"configuration/environment.json",dict(original=load(S/"record.json")["versions"],python=sys.version,
        installed={d.metadata["Name"]:d.version for d in meta.distributions() if d.metadata["Name"]}))
    train=[dict(path=k,sha256=v,bytes=(R/k).stat().st_size) for k,v in sorted(refs.items())]
    csv(out/"data/training_inputs.csv",train)
    rr=pd.read_csv(S/"inference_replay.csv")
    assert rr.same_calls.all() and rr.max_diff.max()<1e-6
    cost=pd.read_csv(S/"retention_cost.csv").query("model=='B' and retain=='B15'")
    assert cost.minimum_FP.item()==18
    write(out/"verification/reproduction_report.md",f"""# N7 recovery checks

All {len(refs)} upstream files agreed with their archived SHA-256 values. The five model training-index arrays matched the original split files. The stored B reconstruction uses the same 20 dense forest draws, features and hyperparameters. After serialization, the maximum discrepancy in core-collapse or envelope probability across all {len(p)} scored parents and all draws was {max(d['max_abs_error'] for d in errors):.3g}. No new estimator or calibration was selected.

The archived [raw-visit replay](../predictions/inference_replay.csv) covered 2,146 external parents at both aggregations. All fixed calls matched. All 12 cutoffs independently reconstructed from the original 295 negative parents. A scalar cutoff retaining the original B15 needs at least 18 false alerts. The 10-FP objective needs different ranking information.

[Forest reconstruction](forest_reproduction.csv) · [Source inventory](../data/training_inputs.csv)""")
    write(out/"v10_n7_baseline_lock.md",f"""# V10.N+++++++ scientific baseline

H is permanent. B is the development benchmark. C and D are diagnostic only. No candidate was promoted. The [model registry](model_registry.json) links frozen H models, reproduced dense forests, B coefficients, C and D heads and predictions. Training membership is per rotation in [training_manifest.csv](data/training_manifest.csv). Development, cutoff and calibration roles for the sparse rerankers are separate from the H columns.

This is a create-only, hash-verified snapshot. The [manifest](verification/sha256_manifest.txt) is pinned outside this directory. [Upstream inputs](verification/source_hashes.json) remain at their original repository paths. Verification requires the archive. SHA-256 detects changes relative to the pin and cannot replace independent custody. A missing or changed file stops verification.

[Reproduction](verification/reproduction_report.md) · [Thresholds](configuration/thresholds.json) · [Feature conventions](configuration/feature_schema.json) · [Aggregation](configuration/aggregation.json)""")
    hashes=digests([p for p in out.rglob("*") if p.is_file()],out)
    write(out/"verification/sha256_manifest.txt","\n".join(f"{v}  {k}" for k,v in hashes.items()))
    verify(hashes,out)

if __name__=="__main__":
    if BASE.exists():
        baseline_check(full=True)
        print("Baseline intact")
    else:
        dst=R/("v10_n7_baseline_build_"+uuid.uuid4().hex)
        assert dst.parent.resolve()==R and BASE.resolve()==R/"v10_n7_baseline"
        build(dst)
        assert not BASE.exists() and dst.resolve().parent==R and not dst.is_symlink()
        dst.rename(BASE)
        write(W/"baseline.sha256",sha(BASE/"verification/sha256_manifest.txt"))
        print("Pinned immutable registry",BASE)
