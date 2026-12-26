"""Locked design and storage of the V9.9 repair study."""
from pathlib import Path
import hashlib
import json
import pandas as pd
from v98_protocol import ROOT as V98, CACHE as CACHE98, CL, sha, jsonfile, PROTOCOL as OLD_DESIGN

ROOT=Path("results/phase_v99")
CACHE=Path("data/phase_v99")
SEED=99008
DESIGN={
    "classes":CL,"frozen_v98_seal":"393764b95e5c30aac6654428e5c51994e1fdd54cd59523561867e2d83c70436a",
    "historical":"Development parents through 2023. Each date is the last available in-window photometric visit; event-year proxy for empty curves only. Keep historical published OOF controls separate.",
    "selection":"Expanding prefix, four later disjoint blocks. Each outer assessment has nested historical selection entirely before calibration, threshold and assessment. Final selection aggregates historical blocked trials only. AP - 0.25 SD(AP) + 0.5 recall at 2% FPR. Ties prefer the preceding model.",
    "admission":"On identical parent IDs require positive mean AP change, positive composite change, positive AP in at least half of blocks, mean ordinary loss increase <=0.025, balanced loss increase <=0.05 and Ia/II recall drops <=0.05. Reject an unqualified repair before testing the next repair. Pairwise evidence additionally needs higher conditional AP on the same class pair. Fixed strengths 0.5 per qualified boundary.",
    "roles":"Historic fit, architecture selection, calibration, threshold, outer assessment ordered by time. Historical subtype supplements enter fitting only when their observation window predates the first held-out date. No opened 2024 challenge or 2025-November 2026 outcome enters selection.",
    "fusion":"F0 legacy joint-index SP_R8. F1 medians, F2 quantiles/IQR, F3 two physically related correlations. Fixed 128-draw comparison with equal parent total and mild square-root weighting as a separate control. Fit quality <=1.2; missing posteriors route to explicit physical fallback.",
    "clock":"Signed ZTF flux; common red-band smoothed peak, g fallback; observed support only; rest-frame time dilation where enabled. Foreground g/r coefficients 3.30/2.29 consistent with the V9.8 Superphot+ control.",
    "threshold":"Calibration and threshold blocks disjoint. Maximize observed recall with FPR <= 0.02 and standardized precision >= 0.70 at prevalence 0.083. Unsupported parents remain in denominators.",
    "fresh":"BTS peak 2026-12-01 through 2027-11-30, disjoint physical identities, public g/r. Interim snapshots exclude last 2 calendar days; append one prediction per new identity before any label opening. Mature light curves require 90 days after peak. End-of-window non-label-dependent evaluation with at least 100 qualified Ibc for promotion.",
    "gates":OLD_DESIGN["milestones"]["stage_one"],"additional":{"recall_at_02_FPR":.60,"paired_loss_upper":.025,"minimum_independent_Ibc":100},
    "bootstrap":"500 stratified paired parent replicates for arm differences, 2000 for the V9.8 final calibration diagnosis.","seed":SEED}
def csv(table,name):
    path=ROOT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("writing-"+path.name)
    table.to_csv(tmp,index=False,compression={"method":"gzip","mtime":0} if path.suffix==".gz" else None)
    tmp.replace(path)
def freeze():
    if sha(V98/"forecast_sha256.json")!=DESIGN["frozen_v98_seal"]:raise ValueError("Unexpected V9.8 forecast seal")
    jsonfile(ROOT/"protocol/design.json",DESIGN,immutable=True)
def save_json(name,data):jsonfile(ROOT/name,data)
