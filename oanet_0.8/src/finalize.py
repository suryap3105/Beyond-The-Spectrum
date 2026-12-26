"""Freeze development-selected artifacts. Does not access the final records."""
from learning import *
from ladder import history,readarm
from g4_amendment import ORDER,ranking_decision,calibration_decision,pool_predictions
from frozen_check import verify
import hashlib
from metrics import prop

M=ROOT/"models"
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def freeze(name,opts,platt):
    t=read_features()
    fit,_=sets(t,2024)
    inner=pd.read_csv(OUT/f"inner_{name}.csv",index_col=0,float_precision="round_trip")
    cfg,n=tune(fit,inner,GRID)
    past=previous(fit,readarm(name))
    cal,cut=policy(past,platt)
    assert not len(past) or (past.fold==2023).all()
    table=augmented(fit,2024) if "dropout" in opts else fit
    models=train(table,name,cfg,opts)
    files={}
    loaded=[]
    for j,model in enumerate(models):
        if isinstance(model,float):raise ValueError("Unexpected degenerate full training")
        file=M/f"{name}_{j}.txt"
        model.save_model(str(file))
        files[file.relative_to(ROOT).as_posix()]=sha(file)
        loaded.append(lgb.Booster(model_file=str(file)))
    # Serialization equivalence on a development-only input sample.
    pd.testing.assert_index_equal(fit.index,fit.sort_index().index)
    sample=fit.iloc[:50]
    np.testing.assert_allclose(predict(models,sample,opts),predict(loaded,sample,opts),rtol=0,atol=1.e-12)
    return dict(model=name,options=opts,features=fields("fixed_phase" in opts),parameters=dict(leaves=cfg[0],trees=cfg[1]),
        training_N=len(fit),inner_N=n,prior_N=len(past),training_rows=len(table),calibration=cal,
        cutoff=cut if np.isfinite(cut) else None,abstain_all=not np.isfinite(cut),artifacts=files)

def lock():
    verify()
    a,opts,champ=history(4)
    z=json.loads((OUT/"chosen.json").read_text())
    assert z["options"]==opts and champ==z["champion"]
    assert [row["attempt"] for row in a]==list(ORDER)
    assert a[-1]["decision"]=="skip_no_time_safe_join"
    for i,row in enumerate(a[:-1]):
        frame=pd.read_csv(OUT/(row["attempt"]+"_metrics.csv"))
        rec=frame[(frame.metric=="AP")&(frame.group=="primary")&(frame.comparison!="estimate")].iloc[0]
        assert row["decision"]==ranking_decision(ORDER[:i],row["attempt"],rec)
    p,_=pool_predictions(pd.read_csv(OUT/"calibration_predictions.csv",float_precision="round_trip"))
    keep,calstats=calibration_decision(p[["parent","y","raw","platt"]])
    assert keep==z["calibrate"]
    if "dropout" in opts:
        from augment import generate
        generate([2024])
    M.mkdir(exist_ok=True)
    baseline=freeze("villar",[],False)
    if champ=="villar":
        final=baseline.copy()
        if keep:
            past=previous(sets(read_features(),2024)[0],readarm(champ))
            cal,cut=policy(past,True)
            final.update(calibration=cal,cutoff=cut if np.isfinite(cut) else None,abstain_all=not np.isfinite(cut))
    else:final=freeze(champ,opts,keep)
    files=[PLAN,"configs/base.json","configs/G4_v2.json","src/approved.py","src/villar.py","src/photometry.py",
           "src/g4_amendment.py","src/learning.py","src/augment.py","src/ladder.py","src/protocol.py","src/native.py",
           "src/metrics.py","src/evaluation.py","src/finalize.py","preregistration/FINAL_LOCK.json",
           "results/frozen_check.csv","requirements.txt","configs/legacy_environment.txt"]
    configuration=dict(author="Surya",final=final,baseline=baseline,seed=SEED,replicates=REP,
       frozen_manifest=sha(ARCH/"verification/sha256_manifest.txt"),files={name:sha(name) for name in files},
       rank="raw",decision="probability >= cutoff, null cutoff means abstain",
       frozen_decision="native score strictly above binding cutoff",host=False,neural_net=False)
    file=Path("configs/final_model.json")
    write(file,json.dumps(configuration,sort_keys=True,indent=2,allow_nan=False))
    write("preregistration/final_model.sha256",sha(file)+"  configs/final_model.json")
    print(final,sha(file),flush=True)
    return configuration

def report(configuration):
    final=configuration["final"]
    winner=final["model"]
    a=pd.read_csv(OUT/"phase6_ladder.csv").fillna("")
    c=pd.read_csv(OUT/"calibration.csv")
    c=c[c.group=="primary"].pivot(index="arm",columns="metric",values="summary").reset_index()
    cal=pd.read_csv(OUT/"calibration_predictions.csv")
    cal=cal[cal.fold.isin(POOL)]
    year=cal.groupby("fold").agg(N=("parent","size"),Ibc=("y","sum"),prior_calibration_N=("prior_N","first"),
        map_used=("changed_map","first"),clipped=("clipped","sum"),raw_calls=("call","sum"),mapped_calls=("mapped_call","sum"))
    key="mapped_call" if final["calibration"] is not None else "call"
    called=cal[key].astype(bool)
    true=int(cal.loc[called,"y"].sum())
    k="baseline" if winner=="villar" else winner
    m=pd.read_csv(OUT/f"{k}_metrics.csv")
    ap=m.loc[(m.group=="primary")&(m.metric=="AP")&(m.arm==winner)&(m.comparison=="estimate"),"summary"].iloc[0]
    precision=prop(true,int(called.sum()))
    recall=prop(true,int(cal.y.sum()))
    statement="No new ranking variant passed." if winner=="villar" else "The last accepted ranking change was "+winner+"."
    write(OUT/"phase6_summary.md",f"""# OANet development decision | Surya

The selected ranking model is **{winner}** with pooled AP {ap}. {statement} These are adaptive development results. All brackets denote 95% intervals except for the separately labelled 99% sensitivity. AP differences use the candidate minus the previous incumbent. No current-year label was used to select a current-year cutoff.

## Ordered ranking comparisons

{md(a.iloc[:3][["attempt","incumbent","AP","paired_AP","adjusted99","decision","minimum_deletion","maximum_deletion"]])}

The final columns give ranges after single parent deletions. A difference whose interval includes zero is inconclusive. We tried three ranking changes. Training copies can enable splits in otherwise constant trees. The first fold is separate. Host features were skipped for lack of timestamped association. The optional neural model was skipped. [Attempt ledger](phase6_ladder.csv) · [Fixed-phase details](fixed_phase_metrics.csv) · [Augmentation](dropout_metrics.csv) · [Two-stage model](two_stage_metrics.csv).

## Separate calibration decision

{md(c)}

Platt decision **{a.iloc[-1].decision}**. The registered Brier and reliability rule alone determines this choice. ECE is the count-weighted absolute calibration gap across ten bins. A paired interval containing zero does not demonstrate an ECE gain. [Calibration tables](calibration.csv) · [Reliability bins](calibration_bins.csv) · [Pooled plot](../figures/reliability_primary.pdf).

{md(year.reset_index())}

With past-year thresholds the selected pipeline made {int(called.sum())} calls, including {true} true positives. Fixed-cut recall was {recall} and precision was {precision}. Wilson intervals condition on the selected decisions. Any result with fewer than five detections is fragile. Undefined precision means no positive calls.

## Proposed G7 artifact

The final training period retains {final['training_N']} parents. The nested configuration has {final['parameters']['leaves']} leaves and {final['parameters']['trees']} boosting rounds. Prior-year threshold and calibration estimates come from {final['prior_N']} eligible held-out development scores. The selected probability map is {final['calibration'] or 'identity'}. The threshold is {final['cutoff'] if final['cutoff'] is not None else 'unattainable, so the classifier abstains on every parent'}. The ranking score remains uncalibrated.

[Configuration](../configs/final_model.json) SHA-256 `{sha("configs/final_model.json")}`

The original lock was created from an author-approved retrospective window. The scoring programs used only the development partition. No final result is available. The G7 decision must be independent of G4.
""")
if __name__=="__main__":
    approved()
    with run(6,"6.7",PLAN):report(lock())
