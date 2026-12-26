"""One-factor F0 trials on the frozen chronological roles."""
from dataclasses import dataclass, fields, replace
from functools import partial

import numpy as np
import pandas as pd
from scipy.special import logit

from v98_heads import Head, tree
from v99_heads import Flat, Recipe, Routed, learner, weights
from v99_reconcile import reconcile
from v99_study import calibration_for, data, infer, prediction_frame
from v99_temporal_split import schedule
from v991_common import CL, bind_inputs, check_roles, write
from v991_identity import excluded


@dataclass(frozen=True)
class Arm:
    weighting: str = "replication"
    strength: float = 0.
    groups: tuple = ()


def repair(control, field, value):
    candidate = replace(control, **{field: value})
    changes = {key.name for key in fields(control)
               if getattr(candidate, key.name) != getattr(control, key.name)}
    if changes != {field}:
        raise ValueError("Expected exactly the declared factor to change")
    return candidate


CONTROL = Arm()
GAMMAS = {"PW0": 0., "PW05": .5, "PW1": 1.}
ARMS = {"F0": CONTROL}
ARMS.update({key: repair(CONTROL, "weighting", key) for key in GAMMAS})
ARMS.update({f"B{w:.2f}": repair(CONTROL, "strength", w) for w in (.10, .25, .50)})
ARMS.update({group: repair(CONTROL, "groups", (group,)) for group in ("D1", "D2", "D3", "D4")})
ORDINARY = ("SN Ib", "SN Ic", "SN Ic-BL")
PEC_IA = ("SN Ia-91bg", "SN Ia-91bg-like", "SN Ia-pec", "SN Iax", "SN Ia-SC", "SN Ia-CSM")


def subtype_mask(h, group):
    if group == "D1":
        return h.subtype.eq("SN IIb")
    if group == "D2":
        return h.subtype.isin(ORDINARY)
    if group == "D3":
        return h.truth.eq("Ibc") & ~h.subtype.isin(ORDINARY)
    if group == "D4":
        return h.truth.eq("Ia") & h.subtype.isin(PEC_IA)
    raise ValueError(group)


def extras(h, block, groups):
    if not groups:
        return np.array([],int), []
    pool = h.iloc[block["extra"]]
    pool = pool[pool.Q_D]
    pool = pool[~excluded(pool)]
    picked = []
    matches = []
    for group in groups:
        target = pool[subtype_mask(pool, group)].sort_index()
        picked.extend(target.index)
        if group != "D4":
            continue
        cols = ["redshift", "peak_mag", "peak_snr", "n_g", "n_r", "pre_span", "post_span"]
        train = h.iloc[block["train"]][cols]
        scale = train.quantile(.75) - train.quantile(.25)
        for subtype in ("SN Ia", "SN II"):
            ordinary = pool[pool.subtype.eq(subtype)].sort_index()
            for oid in target.index:
                if ordinary.empty:
                    break
                distance = ((ordinary[cols] - target.loc[oid, cols].astype(float))
                            / scale.where(scale > 0, 1)).fillna(2.).pow(2).sum(axis=1)
                match = distance.idxmin()
                picked.append(match)
                matches.append((oid, match, float(distance[match])))
                ordinary = ordinary.drop(match)
    extra = h.index.get_indexer(pd.unique(np.array(picked, dtype=str)))
    held = np.concatenate([block[r] for r in ("train", "cal", "threshold", "test")])
    if (set(h.iloc[extra].parent) & set(h.iloc[held].parent)
            or not h.iloc[extra].available_mjd.le(block["train_end"]).all()):
        raise ValueError("Ineligible physical parent in augmentation")
    return extra, matches


def inspect_weights(actuals, env):
    # LightGBM exposes the numerical Dataset consumed by the native booster.
    if env.iteration == 0:
        actuals.append(np.asarray(env.model.train_set.get_weight(), dtype=float))


class ControlledFlat(Flat):
    def fit_control(self, D, idx, route, arm):
        recipe = Recipe()
        y = D.h.iloc[idx].truth.map(CL.index).to_numpy()
        x = D.make(recipe, idx, route)
        self.strength = 0.
        self.pair = None
        if route == "main" and arm.weighting != "replication":
            # Row zero contains a central estimate. Frozen F0 never trains on it.
            rows = np.ascontiguousarray(x[:, 1:])
            count = rows.shape[1]
            w = weights(y, GAMMAS[arm.weighting], count)
            native = []
            estimator = tree(True).set_params(n_jobs=3)
            estimator.fit(rows.reshape(-1, rows.shape[-1]), np.repeat(y, count),
                          sample_weight=w, callbacks=[partial(inspect_weights, native)])
            if len(native) != 1 or not np.allclose(native[0], w, rtol=1e-6):
                raise ValueError("Native LightGBM weights differ")
            total = native[0].reshape(len(y), count).sum(1)
            if not np.allclose(total, weights(y, GAMMAS[arm.weighting])):
                raise ValueError("Incorrect physical-parent total")
            self.recipe, self.route, self.density, self.boundaries = recipe, route, None, {}
            self.model = Head()
            self.model.flat, self.model.hier, self.model.integrate = estimator, False, True
            self.model.mode = "fusion_sp"
            self.model.prior = np.bincount(y, minlength=3) / len(y)
            self.prior = np.bincount(y, weights=total, minlength=3) / total.sum()
            row_counts = np.full(len(idx), count)
        else:
            super().fit(D, idx, recipe, route)
            if route == "main":
                counts = np.bincount(y)
                row_counts = np.maximum(1, np.rint(5 * counts.max() / counts))[y].astype(int)
                total = row_counts.astype(float)
            else:
                row_counts = np.ones(len(y), int)
                total = weights(y, recipe.gamma)
        effective = np.bincount(y, weights=total, minlength=3) / total.sum()
        if not np.allclose(effective, self.prior):
            raise ValueError("Effective class prior mismatch")
        if route == "main" and arm.weighting == "replication":
            if self.model.flat.booster_.dump_model(num_iteration=1)["tree_info"][0]["tree_structure"]["internal_count"] != row_counts.sum():
                raise ValueError("Frozen learner replication count mismatch")
        self.audit = D.h.iloc[idx][["parent", "sample", "subtype", "truth"]].reset_index()
        self.audit = self.audit.assign(route=route, rows=row_counts, total_weight=total)
        return self

    def fit_pair(self, D, train):
        y = D.h.iloc[train].truth.map(CL.index).to_numpy()
        central = D.make(self.recipe, train, self.route)
        if central.ndim == 3:
            central = central[:, 0]
        use = y != 0
        self.pair = learner().fit(central[use], y[use] == 2)
        self.pair_prior = float(np.mean(y[use] == 2))
        self.offset = np.log(self.prior[2] / self.prior[1]) - logit(self.pair_prior)

    def predict(self, D, idx):
        p = super().predict(D, idx)
        if self.strength == 0.:
            return p
        central = D.make(self.recipe, idx, self.route)
        if central.ndim == 3:
            central = central[:, 0]
        logits = logit(self.pair.predict_proba(central)[:, 1].clip(1e-8, 1-1e-8))
        return reconcile(p, np.column_stack([np.zeros(len(p)), logits + self.offset]),
                         [0., self.strength])


class ControlledRouted(Routed):
    def fit_arm(self, D, block, arm, fallback=None):
        self.recipe = Recipe()
        add, self.matches = extras(D.h, block, arm.groups)
        self.train = np.r_[block["train"], add]
        qd, _, _, sp = D.support(self.train)
        self.pop = D.h.iloc[self.train].truth.value_counts(normalize=True).reindex(CL).to_numpy()
        self.models = {}
        for route, use in (("main", qd & sp), ("physical", qd)):
            idx = self.train[use]
            if route == "physical" and fallback is not None:
                self.models[route] = fallback
            else:
                self.models[route] = ControlledFlat().fit_control(D, idx, route, arm)
        self.union_only_ready = False
        return self

    def set_boundary(self, D, strength):
        for model in self.models.values():
            if strength and model.pair is None:
                model.fit_pair(D, D.h.index.get_indexer(model.audit.object_id))
            model.strength = strength


def evaluate(model, D, b, arm):
    cal, threshold = calibration_for(model, D, b)
    ix = b["test"]
    p, d, route = infer(model, D, ix, cal, threshold)
    t = prediction_frame(D.h, ix, p, d, route)
    t = t.assign(fold=b["fold"], arm=arm, threshold=threshold, temperature=cal["temp"])
    return t


def fit_folds(only=None):
    bind_inputs()
    D = data()
    blocks = schedule(D.h)
    check_roles(D.h, blocks)
    for b in blocks[:8]:
        fold = b["fold"]
        control = None
        for arm, spec in ARMS.items():
            if only is not None and arm not in only:
                continue
            path = f"trials/{fold}_{arm}.csv.gz"
            print(f"Fitting historical block {fold} {arm}", flush=True)
            if spec.strength:
                model = control
            else:
                fallback = control.models["physical"] if control and not spec.groups else None
                model = ControlledRouted().fit_arm(D, b, spec, fallback)
            model.set_boundary(D, spec.strength)
            frame = evaluate(model, D, b, arm)
            if arm == "F0":
                control = model
            diagnostics = []
            for name, flat in model.models.items():
                diagnostics.append(dict(route=name, **dict(zip(CL, flat.prior)),
                    native_weight_verified=name == "main" and spec.weighting in GAMMAS,
                    pair_prior=flat.pair_prior if spec.strength else np.nan,
                    log_odds_offset=flat.offset if spec.strength else np.nan))
            write(pd.DataFrame(diagnostics), f"priors/{fold}_{arm}.csv")
            if not spec.strength:
                write(pd.concat([flat.audit for flat in model.models.values()]),
                      f"weights/{fold}_{arm}.csv.gz")
            if spec.groups == ("D4",):
                write(pd.DataFrame(model.matches, columns=["target", "control", "distance"]),
                      f"matches/{fold}_{arm}.csv")
            write(frame, path)


if __name__ == "__main__":
    fit_folds()
