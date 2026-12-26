"""Nested historical selection, paired stability and diagnostic final refit."""
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from v98_protocol import jsonfile, sha, PROTOCOL as ORIGINAL
from v99_protocol import DESIGN, V98
from v99_study import calibration_for, infer, prediction_frame
from v99_temporal_split import available_inner, schedule
from v991_common import CL, OLD, OUT, PROTOCOL, bind_inputs, check_roles, measures, write
from v991_diagnostics import tables
from v991_fit import ARMS, CONTROL, ControlledRouted, evaluate, repair
from v991_intake import extended
from v991_stats import differences, draws, matched, ordered, statistics


def admission(delta, arm):
    ok = ((delta.AP > 1e-12) & (delta.pAUC02 > 1e-12) &
          (delta.log_loss <= .025) & (delta.balanced_loss <= .05) &
          (delta.Ia_recall >= -.05) & (delta.II_recall >= -.05))
    if arm.strength:
        ok &= (delta.low > 1e-12) & (delta.II_boundary_AP > 1e-12) & (delta.Ia_boundary_AP >= -1e-12)
    for group in arm.groups:
        ok &= delta[group] < -1e-12 if group in ("D1","D4") else delta[group] > 1e-12
    return ok


def frozen_objective(frame):
    blocks = pd.DataFrame([measures(t) for _, t in frame.groupby("fold")])
    objective = blocks.AP.mean() - .25*blocks.AP.std(ddof=0) + .5*blocks.low.mean()
    return blocks, objective


class Selection:
    def __init__(self):
        self.D = extended()
        self.blocks = schedule(self.D.h)
        check_roles(self.D.h, self.blocks)
        self.arms = ARMS.copy()
        self.frames = {}
        for name in ARMS:
            stem = "D2_acquired" if name == "D2" else name
            self.frames[name] = {k: pd.read_csv(OUT/f"trials/{k}_{stem}.csv.gz") for k in range(8)}
        self.trace, self.stability, self.selected = [], [], []

    def frame(self, name, folds):
        for fold in folds:
            if fold not in self.frames[name]:
                b = self.blocks[fold]
                model = ControlledRouted().fit_arm(self.D, b, self.arms[name])
                t = evaluate(model, self.D, b, name)
                self.frames[name][fold] = t
                write(t, f"trials/{fold}_{name}.csv.gz")
                write(pd.concat([m.audit for m in model.models.values()]), f"weights/{fold}_{name}.csv.gz")
        return ordered(pd.concat([self.frames[name][i] for i in folds]))

    def select(self, outer):
        inner = available_inner(self.blocks, outer)
        baseline = self.frame("F0", inner)
        w = draws(baseline)
        reference = statistics(baseline, w)
        b, j0 = frozen_objective(baseline)
        scores = {"F0": np.full(len(w), -np.inf)}
        survivors, old_scores, admission_flags = [], {"F0":j0}, {}

        def compare(name):
            spec = self.arms[name]
            candidate = self.frame(name, inner)
            matched(baseline, candidate)
            delta = statistics(candidate, w) - reference
            ok = admission(delta, spec)
            if len(spec.groups) > 1:
                for constituent in spec.groups:
                    ok &= admission_flags[constituent]
            admission_flags[name] = ok
            scores[name] = np.where(ok, delta.pAUC02, -np.inf)
            a, j = frozen_objective(candidate)
            block_delta = a.mean() - b.mean()
            old_ok = (j > j0 and block_delta.AP > 0 and
                      (a.AP > b.AP+1e-12).sum()*2 >= len(a) and block_delta.log_loss <= .025
                      and block_delta.balanced_loss <= .05 and min(block_delta.Ia_recall,block_delta.II_recall) >= -.05)
            if spec.strength:
                old_ok = old_ok and block_delta.II_boundary_AP > 0
            if old_ok:
                old_scores[name] = j
            if name in ("D1","D2","D3","D4") and ok.iloc[0]:
                survivors.append(name)
            self.trace.append(dict(outer=outer, arm=name, inner_folds="|".join(map(str,inner)),
                admissible=bool(ok.iloc[0]), frozen_admissible=bool(old_ok), delta_J=j-j0,
                resampled_admission=ok.iloc[1:].mean(), **{"delta_"+k:v for k,v in delta.iloc[0].items()}))

        for name in list(ARMS)[1:]:
            compare(name)
        if len(survivors) >= 2:
            name = "D5_" + "_".join(survivors)
            self.arms[name] = repair(CONTROL, "groups", tuple(survivors))
            self.frames.setdefault(name, {})
            compare(name)
        choices = pd.DataFrame(scores).idxmax(axis=1)
        winner = choices.iloc[0]
        old_winner = max(old_scores, key=old_scores.get)
        for name in scores:
            self.stability.append(dict(outer=outer, arm=name, winner=winner,
                bootstrap_selections=int(choices.iloc[1:].eq(name).sum()), replicates=len(w)-1))
        self.selected.append(dict(outer=outer, selected=winner, frozen_objective=old_winner))
        return winner, old_winner

    def run(self):
        baseline = self.frame("F0", range(4,8))
        frozen = pd.read_csv(OLD/"controls/fixed_parent_forecasts.csv.gz").query("arm=='F0'")
        frozen = ordered(frozen)
        matched(frozen, baseline)
        if (not np.allclose(frozen[CL], baseline[CL], atol=1e-10, rtol=0) or
                not frozen.decision.equals(baseline.decision)):
            raise ValueError("F0 refit differs from frozen chronological control")
        fixed = {("outer 4-7",key): self.frame(key,range(4,8)) for key in ARMS}
        by_block = []
        for (_, key), frame in fixed.items():
            for fold, t in frame.groupby("fold"):
                by_block.append(dict(fold=fold, arm=key, **measures(t)))
        write(pd.DataFrame(by_block), "historical/block_metrics.csv")
        outer, old = [], []
        for k in range(4,9):
            winner, original = self.select(k)
            if k < 8:
                outer.append(self.frame(winner,[k]))
                old.append(self.frame(original,[k]))
        nested = pd.concat(outer)
        fixed["outer 4-7","nested selection"] = nested
        fixed["outer 4-7","frozen objective selection"] = pd.concat(old)
        tables(fixed, "historical")
        intervals = [dict(arm=k, **differences(t, baseline)) for (_,k), t in fixed.items()]
        write(pd.DataFrame(intervals), "historical/paired.csv")
        write(pd.DataFrame(self.trace), "historical/admission.csv")
        write(pd.DataFrame(self.stability), "historical/selection_stability.csv")
        write(pd.DataFrame(self.selected), "historical/selected.csv")
        write(nested, "historical/nested_forecasts.csv.gz")
        delta = next(x for x in intervals if x["arm"] == "nested selection")
        stability = next(x for x in self.stability if x["outer"]==8 and x["arm"]==winner)
        gate = bool(winner != "F0" and delta["pAUC02_lo"] > 0 and delta["AP_lo"] > 0
                    and stability["bootstrap_selections"] > stability["replicates"]/2)
        result = dict(final_historical_choice=winner, registration_qualified=gate,
            AP_delta95=[delta["AP_lo"],delta["AP_hi"]], pAUC02_delta95=[delta["pAUC02_lo"],delta["pAUC02_hi"]],
            selection_frequency=stability["bootstrap_selections"]/stability["replicates"],
            promoted=False, prospective_labels_opened=False)
        self.refit(winner, result)

    def refit(self, winner, result):
        D = self.D
        b = self.blocks[-1]
        spec = self.arms[winner]
        model = ControlledRouted().fit_arm(D, b, spec)
        model.set_boundary(D, spec.strength)
        cal, threshold = calibration_for(model, D, b)
        dest = OUT/"research_fit"
        dest.mkdir(exist_ok=True)
        checkpoint = dest/"model.joblib"
        seal = dest/"identity.json"
        inputs = [PROTOCOL,OLD/"deployment/input_seal.json",OUT/"acquisition/qualified.csv",
                  OUT/"historical/admission.csv",OUT/"historical/selected.csv",
                  Path("results/phase_v96/identity_records.csv.gz")]
        inputs.extend(Path("scripts")/f"v991_{part}.py" for part in
                      ("common","fit","intake","identity","select","stats"))
        digests = {str(path):sha(path) for path in inputs}
        if seal.exists():
            identity = json.loads(seal.read_text())
            if (sha(checkpoint) != identity["model_sha256"] or identity["arm"] != winner
                    or identity["inputs"] != digests):
                raise ValueError("Previously sealed research fit differs")
            cp = joblib.load(checkpoint)
            model, cal, threshold = cp["model"], cp["cal"], cp["threshold"]
        else:
            tmp = dest/"model.tmp"
            joblib.dump(dict(model=model, cal=cal, threshold=threshold, legacy_columns=D.bank["legacy_columns"]),tmp,compress=2)
            tmp.replace(checkpoint)
            jsonfile(seal, dict(arm=winner, model_sha256=sha(checkpoint), protocol_sha256=sha(PROTOCOL),inputs=digests,
                training_parents=D.h.iloc[model.train].parent.tolist(), threshold=threshold,
                calibration_parents=D.h.iloc[b["cal"]].parent.tolist(),
                threshold_parents=D.h.iloc[b["threshold"]].parent.tolist()), immutable=True)
        if result["registration_qualified"]:
            registration = OUT/"prospective_registration.json"
            if not registration.exists():
                jsonfile(registration, dict(registered_utc=datetime.now(timezone.utc).isoformat(),
                    arm=winner, identity_sha256=sha(seal), protocol_sha256=sha(PROTOCOL),
                    inclusion="First enrollment after registration, forecast committed before label access.",
                    milestones=ORIGINAL["milestones"], additional=DESIGN["additional"],
                    first_label_opening="2028-03-03", minimum_qualified_Ibc=100), immutable=True)
        ix = np.flatnonzero(D.h["sample"].eq("future"))
        p, d, route = infer(model, D, ix, cal, threshold)
        forecasts = prediction_frame(D.h, ix, p, d, route).drop(columns=["truth","subtype"])
        write(forecasts, "research_fit/later_forecasts.csv.gz", immutable=True)
        jsonfile(dest/"forecast_seal.json", {str(path):sha(path) for path in
                 (seal, PROTOCOL, dest/"later_forecasts.csv.gz")}, immutable=True)
        jsonfile(OUT/"decision.json",result)
        labels = pd.read_csv(V98/"independent_evaluation/labels.csv").rename(columns={"type":"subtype"})
        all_rows = forecasts.merge(labels[["object_id","parent","truth","subtype"]],
                        on=["parent","object_id"], how="left", validate="one_to_one")
        labelled = all_rows[all_rows.truth.isin(CL)]
        later = {("later Q_D",winner):labelled[labelled.Q_D & labelled.redshift.gt(0)],
                 ("later Q_U",winner):labelled[labelled.Q_U & labelled.redshift.gt(0)],
                 ("later enrolled",winner):labelled}
        tables(later, "retrospective")
        write(all_rows.groupby(["truth","Q_D","Q_U","S_m","decision"],dropna=False).size()
              .rename("parents").reset_index(), "retrospective/enrollment.csv")
        from predict_ztf_v99 import classify
        fixture = OLD/"verification"
        read = lambda path: pd.read_csv(fixture/path,float_precision="round_trip")
        replay = classify(read("replay_detections.csv.gz"),read("replay_hosts.csv"),
                          read("replay_forced.csv.gz"),checkpoint).set_index("object_id")
        expected = forecasts.set_index("object_id").loc[replay.index]
        error = (expected[CL]-replay[CL]).abs().max(axis=1)
        columns = ["route","decision","S_m","Q_D","Q_U"]
        match = replay[columns].eq(expected[columns]).all(axis=1)
        if not match.all() or error.max()>2e-6:
            raise ValueError("Research checkpoint raw replay differs")
        write(pd.DataFrame(dict(object_id=replay.index,max_delta=error.values,decisions_and_support=match.values)),
              "research_fit/raw_replay.csv")


if __name__ == "__main__":
    bind_inputs()
    Selection().run()
