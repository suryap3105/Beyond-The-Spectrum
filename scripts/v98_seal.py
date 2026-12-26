"""Select independently per outer split, forecast secondary views, and seal before opening labels."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from v98_fit import ARMS,CHECK,PRED,forecast,decision
from v98_protocol import CACHE,ROOT,OLD,csv,jsonfile,sha

STRESS=["early","sparse","g_only","r_only"]


def confirm_operating_points():
    from v98_frontier import choose
    for model_path in CHECK.glob("*.joblib"):
        cp=joblib.load(model_path)
        calpath=ROOT/"calibration"/(model_path.stem+".csv.gz")
        cal=pd.read_csv(calpath,float_precision="round_trip")
        target="truth" if cp["task"]=="three" else "five"
        if set(cal.object_id)!=set(cp["calibration"]):raise ValueError("Calibration identities changed")
        threshold=choose(cal[target].eq("Ibc"),cal.Ibc.to_numpy(),cal.support.to_numpy())
        prior=cal[target].value_counts(normalize=True).reindex(cp["classes"]).to_numpy()
        change_threshold=threshold!=cp["threshold"]
        if not change_threshold and np.array_equal(cp.get("calibration_prior"),prior):continue
        cp["calibration_prior"]=prior
        # Replay the registered rule from calibration rows alone, including
        # abstentions in both class denominators, before freezing forecasts.
        cp["threshold"]=threshold
        if change_threshold:
            for path,table in [(calpath,cal),(PRED/calpath.name,pd.read_csv(PRED/calpath.name,float_precision="round_trip"))]:
                table["decision"]=decision(table[cp["classes"]].values,threshold,cp["classes"],table.support)
                table["threshold"]=threshold
                csv(table,path.relative_to(ROOT))
        tmp=model_path.with_suffix(".partial")
        joblib.dump(cp,tmp,compress=2);tmp.replace(model_path)


def run():
    if (ROOT/"forecast_sha256.json").is_file():
        from v98_score import check_lock
        check_lock()
        return
    for regime in ("full","unknown_z"):
        for fold in [*range(10),-1]:
            for task,arms in [("three",ARMS),("five",("A_detect","SP_R5_R6","SP_R8"))]:
                for name in arms:
                    key=f"{task}_{regime}_{fold}_{name}"
                    if not all(p.is_file() for p in (CHECK/(key+".joblib"),PRED/(key+".csv.gz"),
                                                       ROOT/"calibration"/(key+".csv.gz"))):
                        raise FileNotFoundError("Incomplete pre-opening comparison "+key)
    confirm_operating_points()
    decisions=[];deploy={};future=[]
    for regime in ("full","unknown_z"):
        for fold in [*range(10),-1]:
            scores=[]
            for name,cfg in ARMS.items():
                k=f"three_{regime}_{fold}_{name}"
                if not (PRED/(k+".csv.gz")).exists():raise FileNotFoundError(k)
                ck=joblib.load(CHECK/(k+".joblib"))
                scores.append(dict(name=name,cal_AP=ck["cal_AP"],cal_loss=ck["cal_loss"],candidate=cfg[2]))
            frame=pd.DataFrame(scores)
            winner=frame[frame.candidate].sort_values(["cal_AP","cal_loss","name"],ascending=[False,True,True]).iloc[0]["name"]
            frame["fold"]=fold;frame["regime"]=regime;frame["selected"]=frame.name.eq(winner)
            decisions.append(frame)
            path=CHECK/f"three_{regime}_{fold}_{winner}.joblib"
            ck=joblib.load(path)
            if fold==-1:
                deploy[regime]=dict(checkpoint=path.as_posix(),name=winner,temperature=ck["temperature"],threshold=ck["threshold"])
                if "E" in ARMS[winner][0]:deploy[regime]["encoder"]=(CACHE/"encoder"/f"{regime}_{fold}.pt").as_posix()
            tab=pd.read_csv(PRED/(path.stem+".csv.gz"))
            from v98_heads import evidence_score
            tab["Ibc_evidence_score"]=evidence_score(tab[ck["classes"]].values,ck["calibration_prior"],ck["classes"].index("Ibc"))
            csv(tab.assign(selected_arm=winner),"sealed_forecasts/"+f"selected_{regime}_{fold}.csv.gz")
            if regime=="full":
                for view in STRESS:
                    stress=forecast(ck,regime,fold,ck["test"],view)
                    stress["Ibc_evidence_score"]=evidence_score(stress[ck["classes"]].values,ck["calibration_prior"],ck["classes"].index("Ibc"))
                    csv(stress.assign(selected_arm=winner),"sealed_forecasts/"+f"selected_{view}_{fold}.csv.gz")
    csv(pd.concat(decisions),"calibration/selection.csv")
    jsonfile(ROOT/"protocol/deployment.json",deploy,immutable=True)
    files=[*PRED.glob("*.csv.gz"),*CHECK.glob("*.joblib"),*(ROOT/"calibration").glob("*.csv*"),
           *(ROOT/"protocol").glob("*"),*(ROOT/"lineage").glob("*"),*(CACHE/"encoder").glob("*.pt"),
           *(CACHE/"bank").glob("*"),*(ROOT/"baseline_reproduction").glob("future_v97_*.csv.gz")]
    files += [ROOT/"acquisition"/n for n in ["accepted_visits.csv.gz","sources.csv","coverage.csv.gz","host_associations.csv.gz"]]
    files += [Path("scripts")/("v98_"+name+".py") for name in
              ("acquire","protocol","curves","split","frontier","forced","bank","features","legacy","encoder","heads","fit","hosts","objectives","shape","posterior","packets","superphot","seal")]
    files.append(Path("scripts/predict_ztf_v98.py"))
    files.append(ROOT/"baseline_reproduction/posterior_inventory.csv.gz")
    files.extend((CACHE/"release").glob("*"))
    files += [CACHE/n for n in ["curves.joblib","forced_curves.joblib","ssl_curves.joblib"]]
    if len(list((ROOT/"baseline_reproduction").glob("future_v97_*.csv.gz")))!=21:raise ValueError("Incomplete frozen V9.7 reference")
    if not (PRED/"published_fold0_native.csv.gz").is_file():raise ValueError("Incomplete published comparator")
    if any(len(pd.read_csv(PRED/f"selected_{v}_-1.csv.gz"))!=len(pd.read_csv(ROOT/"lineage/future.csv").query("reason.isna()",engine="python")) for v in ["full","unknown_z",*STRESS]):
        raise ValueError("Missing temporal forecasts")
    from verify_ztf_v98 import raw
    raw()
    files.append(ROOT/"verification/raw_input.csv")
    jsonfile(ROOT/"forecast_sha256.json",{str(p):sha(p) for p in sorted(set(files))},immutable=True)


if __name__=="__main__":run()
