"""Frozen design, historical seals, taxonomy and immutable research products for PHASE-ZTF."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path("results/phase_v98")
OLD = Path("results/phase_v97/ztf")
CACHE = Path("data/phase_v98")
CL = ["Ia", "II", "Ibc"]
FIVE = ["Ia", "II", "IIn", "SLSN-I", "Ibc"]
SEED = 98031
PRIOR = .083
PROTOCOL = {
    "domain": "Native ZTF g/r. One row per physical parent. All subsequent cohorts retain failures.",
    "development": "Historical V9.7 development. Known-z outer folds follow released z fold. Unknown-z uses released no-z fold. No temporal training.",
    "supplement": "Historical vetted supplement plus exact spectroscopic BTS Ibc April-December 2024, with name, 3 arcsec and peer overlap veto against historical and later populations. Only training roles.",
    "future": ["2025-01-01", "2026-11-30"],
    "future_population": "BTS subsample=sn, discovery ID in ZTF25/26, peak within fixed calendar, pass alias, peer and historical 3 arcsec veto. Blind metadata read before fit. Target 100 scored Ibc.",
    "taxonomy": "Published five uses exact release Label. All 48 SLSN-II are IIn in that release. Three-family truth uses frozen PHASE family mapping (SLSN-II excluded). Compare release pII+pIIn and condition on Ia/II/Ibc.",
    "controls": "Historical V9.7, published five/three-way probabilities, frozen source and checksums. Opened Q1 2024 is historical only.",
    "decision": "Stratified parent holdout 20% of outer-training historical qualified parents. Fit temperature on calibration log loss, pick maximum calibration recall with FPR <= .02 and standardized precision >= .70. Break ties by lower FPR then higher threshold. If no positive point qualifies, call no Ibc. Fallback between Ia and II by larger probability. Descriptive outer ROC never selects a decision.",
    "models": "Same parent splits for matched arms. Decision-independent metrics on calibrated probabilities. Select among candidate arms on calibration average precision; ties by natural-frequency loss then name. No temporal outcome enters selection, thresholds or representation.",
    "forced": "Matched A detections, B available forced visits, C deduplicated union, D uncertainty propagation. Retain signed low-SNR flux, never substitute limiting flux for an observed flux. Reject invalid status/uncertainty and document unavailable flux or baselines.",
    "posterior": "Original ZTF priors with upstream SVI if runnable; joint draws kept by parent. Also evaluate an empirical joint measurement-error propagation arm. Distinguish sampler and analytic model from archived training products.",
    "ssl": "Native signed flux, uncertainty, time gaps and band. Masked reconstruction and subset consistency. Outer test and calibration parents excluded. Additional unlabelled curves only after name and coordinate veto.",
    "ranking": "Hard II/Ia negatives selected in training using internal out-of-fold scores and measured covariates. No test or calibration mining.",
    "probability_margin": .025,
    "paired": "95% upper stratified parent-bootstrap bound on candidate minus V9.7 log loss <= .025 for matched development. Report delta AP and balanced loss.",
    "milestones": {"intermediate": dict(recall=.50,precision_083=.70,AP=.55,macro_F1=.78,log_loss=.25,balanced_loss=.70,recall_at_02_FPR=.55),
        "stage_one":dict(recall=.60,precision_083=.70,AP=.65,macro_F1=.80,log_loss=.60,balanced_loss=.65,FPR=.04),
        "additional":dict(recall_at_02_FPR=.60), "final":dict(recall=.80,precision_083=.80,AP=.85,macro_F1=.85,log_loss=.40,balanced_loss=.45,FPR=.02)},
    "promotion": "Require all original gates on qualified OOF and independent temporal data, stronger low-FPR point, paired nondegradation, verified lineage/replay and adequate independent evidence. Final FPR is strict.",
    "secondary": "Full enrollment, classwise selection, no-z, first 14 days, alternate nights, g alone, r alone. Five-family and original publication scored separately. Host context requires association confidence and epoch provenance.",
    "seed": SEED
}


def sha(path):
    with Path(str(path).replace("\\","/")).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jsonfile(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    if immutable and path.exists() and path.read_bytes() != data:
        raise ValueError(f"Frozen product changed: {path}")
    if not path.exists() or path.read_bytes() != data:
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(data)
        tmp.replace(path)


def csv(frame, name):
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    # Matching the destination basename keeps the gzip header reproducible.
    with TemporaryDirectory(dir=path.parent, prefix=".stage-") as directory:
        staged=Path(directory)/path.name
        frame.to_csv(staged,index=False,compression={"method":"gzip","mtime":0} if path.suffix==".gz" else None)
        staged.replace(path)


def freeze():
    spec = pd.read_csv("data/phase_v8/dataset_spec_pruned.csv")
    release = pd.read_csv("data/phase_v96/superphot_published_probs.csv")
    joined = spec.merge(release, left_on="NAME", right_on="Name", validate="one_to_one")
    joined["released_five"] = joined.Label.map(dict(enumerate(FIVE)))
    h = pd.read_csv(OLD / "roster.csv").set_index("object_id")
    joined["phase_three"] = joined.NAME.map(h.truth).fillna("excluded")
    assert len(joined) == 6061 and (joined.loc[joined.CLASS.eq("SLSN-II"),"released_five"] == "IIn").sum() == 48
    csv(joined.groupby(["CLASS","released_five","phase_three"]).size().rename("parents").reset_index(), "protocol/taxonomy.csv")
    paths = {str(OLD / "forecast_lock.json"), str(OLD / "manifest.csv"), str(OLD / "acceptance.csv"),
             str(OLD / "published_redshift_probs.csv"), "data/phase_v96/superphot_published_probs.csv",
             "results/phase_v5/opened_case_audit.csv", "results/phase_v9/model_lock.json","results/phase_v9/external_lock.json"}
    for lock in [OLD/"forecast_lock.json",Path("results/phase_v9/model_lock.json"),Path("results/phase_v9/external_lock.json")]:
        for path, expected in json.loads(lock.read_text()).items():
            if sha(path) != expected:
                raise ValueError(f"Historical seal mismatch: {path}")
            paths.add(path)
    jsonfile(ROOT/"protocol/design.json", PROTOCOL, immutable=True)
    paths.update(str(ROOT/"protocol"/name) for name in ["design.json","taxonomy.csv"])
    jsonfile(ROOT/"protocol/historical_sha256.json",{p:sha(p) for p in sorted(paths)},immutable=True)


if __name__ == "__main__":
    freeze()
