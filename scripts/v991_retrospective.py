"""Descriptive transport of the prespecified fixed arms to the already-open cohort."""
import numpy as np
import pandas as pd

from v98_protocol import jsonfile, sha
from v99_protocol import V98
from v99_study import calibration_for, infer, prediction_frame
from v99_temporal_split import schedule
from v991_common import CL, OUT, bind_inputs, write
from v991_diagnostics import tables
from v991_fit import ARMS, ControlledRouted, subtype_mask
from v991_intake import extended
from v991_stats import differences


def run():
    bind_inputs()
    D = extended()
    b = schedule(D.h)[-1]
    ix = np.flatnonzero(D.h["sample"].eq("future"))
    forecasts = []
    for name, spec in ARMS.items():
        if spec.strength:
            model = control
        else:
            fallback = control.models["physical"] if name!="F0" and not spec.groups else None
            model = ControlledRouted().fit_arm(D,b,spec,fallback)
        model.set_boundary(D,spec.strength)
        cal, threshold = calibration_for(model,D,b)
        p, d, r = infer(model,D,ix,cal,threshold)
        t = prediction_frame(D.h,ix,p,d,r).drop(columns=["truth","subtype"])
        forecasts.append(t.assign(arm=name,threshold=threshold,temperature=cal["temp"]))
        if name == "F0":
            control = model
    relative = "later_fixed/forecasts.csv.gz"
    write(pd.concat(forecasts),relative,immutable=True)
    path = OUT/relative
    jsonfile(path.with_name("seal.json"),{str(path):sha(path)},immutable=True)
    labels = pd.read_csv(V98/"independent_evaluation/labels.csv").rename(columns={"type":"subtype"})
    full = pd.concat(forecasts).merge(labels[["object_id","parent","truth","subtype"]],
                       on=["object_id","parent"],how="left",validate="many_to_one").assign(fold=-1)
    known = full[full.truth.isin(CL)]
    fixed = {}
    effects = []
    for name, t in known.groupby("arm",sort=False):
        fixed["later Q_D",name] = t[t.Q_D & t.redshift.gt(0)]
        fixed["later enrolled",name] = t
        if name in ("F0","D1","D2","D3","D4"):
            for g in ("D1","D2","D3","D4"):
                rows = fixed["later Q_D",name]
                target = rows[subtype_mask(rows,g)]
                effects.append(dict(arm=name,group=g,parents=len(target),Ibc_calls=target.decision.eq("Ibc").sum(),
                                    call_fraction=target.decision.eq("Ibc").mean()))
    tables(fixed,"later_fixed")
    write(pd.DataFrame(effects),"later_fixed/augmentation_targets.csv")
    write(pd.DataFrame([dict(arm=name,**differences(fixed["later Q_D",name],fixed["later Q_D","F0"]))
                        for name in ARMS]),"later_fixed/paired.csv")


if __name__ == "__main__":
    run()
