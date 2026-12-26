"""Paper supplement sourced from the fixed pre-R0 Git history and development tuning records."""
from core import *

# Commit identifies the decision or result. Separate entries for skips and diagnostics.
PATHS=[
("bc8671a","History","Registered","Historical label and cutoff replay with Holm, Wilson and influence checks."),
("02c5846","History","Rechecked","Frozen H and B at pipeline, published, minus/plus two and minus/plus five days. Timing only."),
("20fd5c8","History","Audit","Overlap of the seen timing panel with prior roles. No new holdout."),
("f65cd44","History","Audit","Strict historical thresholds, selection and aggregation reconciled."),
("4d1db23","History","Dropped","Profile acceptance checks and GP bracketing audited. No GP branch in rolling evaluation."),
("89f20a4","History","Audit","Historical classes retained in old analyses. New endpoint limited to Ib, Ic, Ic-BL and Ib/c."),
("69ac1e7","Drift","Registered","Period prediction, features and balanced B copy ablations."),
("bc3ddd9","Drift","Superseded","Legacy feature reconstruction. Older guard matrix failed score replay."),
("3a730c5","Drift","Recovered","Use native H schedule and pre-trigger limits, verify score replay."),
("6557e86","Drift","Diagnostic","Period LightGBM with 120 trees and 15 leaves on H inputs, B dense fields and phase spread. Five stratified splits."),
("bcebbb2","Drift","Diagnostic","Period split gain for feature ranking. No Ibc selection."),
("e74b6b0","Drift","Addendum","Exact KS sensitivity and shared subtype comparison."),
("1c35dcc","Drift","Diagnostic","Shared subtype and finite support checks."),
("2cdb6d5","Drift","Reference","Refit B copy with no deletion. ExtraTrees with median and missing indicators, residual ridge with fixed H offset, original B cut."),
("2cdb6d5","Drift","Rejected","Same B copy without five leading drift predictors per split."),
("2cdb6d5","Drift","Rejected","Same B copy without ten leading drift predictors per split."),
("2cdb6d5","Drift","Rejected","Same B copy without twenty leading drift predictors per split."),
("fb92af3","Data","Registered","Public catalog and alert selection, quality cuts, prior use."),
("d110a81","Data","Addendum","Broker recovery and one history per object. Fink or archived ALeRCE."),
("57402ad","Data","Screen","Extend identity and historical role checks beyond initial manifests."),
("79ddef7","Data","Screen","Distinguish registry identity from known usage and coordinate ambiguity."),
("6efbc93","Protocol","Draft","Rolling development plan, no scores under this draft."),
("1120d85","Protocol","G3 approved","Peak year and exact agreement. Exclude role and proximity hits for the matched population, retain registry-only identities."),
("3db0a94","Protocol","Specification","Band fits, support, parameter bounds, dropout, inner grid, historical cutoffs and calibration."),
("5ea450b","Protocol","G4 v1 refused","Platt had an AP gate. First-fold and host rules required revision. No scores."),
("f91fabb","History","Post hoc","Historical subtype bounds and false calls. Original decisions unchanged."),
("c85e4f6","Protocol","G4 v2","Exclude 2019 scores from every choice. Fixed order of three changes. Skip hosts. Brier and reliability decide Platt."),
("50ddef0","Protocol","G4 v2 approved","Development only. Positive lower paired 95 percent bound on AP gain required for each ranking change."),
("1899dca","Rolling","Frozen H","Native photometric histories and extinction input, rotation mean and strict archived H cut. Supported historical subset."),
("1899dca","Rolling","Frozen B","Native balanced model with H offset and residual inputs. Strict archived B cut on the same supported subset."),
("dae02cb","Rolling","Baseline V","Class-balanced Villar LightGBM. Two band fits, residuals, success flags and three colors. Inner rolling AP grid."),
("21fdd7c","Rolling","Prior","Training prevalence only. No light-curve features."),
("21fdd7c","Rolling","Logistic","Standardized observed g/r brightest magnitudes and span. L2, C=1, training data only."),
("9482f16","Rolling","Context","Common support and full baseline contrasts. Literature figures were context only."),
("1bc978e","Ranking","Rejected F","V with amplitude and slope replaced by fractional day rates at +10 and +30 days. Remove fit flags and residuals."),
("8333ceb","Ranking","Training copies","Point dropout, entire band loss and an earlier-year gap distribution. Augmented copies stay with their parent."),
("64a3f51","Ranking","Retained A","Original V features and three training copies. One total pre-balance weight per parent."),
("f825dca","Ranking","Rejected","A with non-Ia gate times conditional Ibc probability versus II. Shared inner tree configuration."),
("8099292","Ranking","Skipped","Public host offset, color and photo-z excluded because discovery-time linkage was unverified."),
("e168770","Calibration","Retained","One positive Platt map on eligible earlier out-of-fold logits, identity fallback. Brier and ten-bin ECE only. Raw rank preserved."),
("b70a924","Ranking","Skipped","Optional time-series neural model not fitted. No isotonic alternative tried."),
("2e39d45","Decision","Original policy","Highest recall attaining at least half precision on latest eligible past scores. Higher cutoff for ties. Otherwise abstain. Transform finite cutoff for Platt."),
("6cc25dd","Decision","G7 refused","Original frozen configuration retained. No opening."),
("e9b3f58","Decision","Amendment","One subsequent rule on saved decisions. Require positive lower bounds for recall gain and precision above prevalence. Prespecify exposure checks and inconclusive AP rule."),
("69ace16","Decision","Revised policy","Highest cutoff capturing at least half prior positives. Include all ties. V and A only. No history or insufficient classes gives no calls."),
("69ace16","Diagnostics","Addendum","After seeing a boundary tie, register analysis of fit support without changing decisions."),
("f940a23","Diagnostics","Reported","Exposure, matched and strict AP, and fit support. No new variants."),
("79ca6cd","Decision","Candidate only","Revised cutoffs with unchanged weights and calibration. Requires fresh G7 approval."),
("c0f8660","Diagnostics","Reported","Original and exploratory results together. Replays and numerical checks are not new candidates."),
("8ca7ff2","R0","Diagnostic only","Trace tied inputs, eligibility and paired AP contributions. No selection, budget experiment or model fitting.")
]
ARMS={"prior":"21fdd7c","logit":"21fdd7c","villar":"dae02cb","fixed_phase":"1bc978e","dropout":"64a3f51","two_stage":"f825dca"}

def paths(out):
    log=git("log","--reverse","--format=%H%x09%aI%x09%s","8ca7ff2").splitlines()
    by={}
    for line in log:
        sha1,stamp,title=line.split("\t",2)
        by[sha1[:7]]=dict(commit=sha1,local=stamp,UTC=dt.datetime.fromisoformat(stamp).astimezone(dt.timezone.utc).isoformat(),subject=title)
    rows=[dict(stage=stage,status=state,choice=choice,**by[key]) for key,stage,state,choice in PATHS]
    save(out,"decision_history",rows)
    specs=[];settings=[];thresholds=[]
    for key,ref in ARMS.items():
        path="results/tuning_"+key+".csv"
        f=pd.read_csv(path)
        n=1 if key in ["prior","logit"] else 4
        require(f.groupby("year").size().eq(n).all() and f.groupby("year").selected.sum().eq(1).all(),"Missing setting")
        if n==4:
            require(all(set(zip(z.leaves,z.trees))=={(a,b) for a in (7,15) for b in (80,160)} for _,z in f.groupby("year")),"Missing grid")
        settings.append(f.assign(committed=by[ref]["UTC"],commit=by[ref]["commit"],diagnostic=f.year.eq(2019)))
        pred="results/oof_"+key+".csv"
        blob=subprocess.check_output(["git","show",B+":"+pred])
        require(hashlib.sha256(blob).hexdigest()==sha(pred),"Development log changed")
        y=pd.read_csv(pred,float_precision="round_trip",usecols=["fold","cut","y"])
        for yr,g in y.groupby("fold"):
            require(g.cut.nunique()==1,"Cutoff changed within fold")
            thresholds.append(dict(arm=key,year=yr,diagnostic=yr==2019,N=len(g),Ibc=int(g.y.sum()),rule="original",
                raw_cut=g.cut.iloc[0],decision_cut=g.cut.iloc[0],commit=by[ref]["commit"],UTC=by[ref]["UTC"]))
    pl=pd.read_csv(I["calibration"],float_precision="round_trip")
    for yr,g in pl.groupby("fold"):
        thresholds.append(dict(arm="dropout+Platt",year=yr,diagnostic=yr==2019,N=len(g),Ibc=int(g.y.sum()),rule="original",
            raw_cut=g.cut.iloc[0],decision_cut=g.mapped_cut.iloc[0],commit=by["e168770"]["commit"],UTC=by["e168770"]["UTC"]))
    new=pd.read_csv(I["thresholds"],float_precision="round_trip")
    for r in new.itertuples():
        z=pl[pl.fold.eq(r.year)]
        thresholds.append(dict(arm="dropout+Platt" if r.arm=="final" else "villar",year=r.year,diagnostic=r.year==2019,
            N=len(z) if len(z) else None,Ibc=int(z.y.sum()) if len(z) else None,rule="revised" if len(z) else "revision proposed only",
            raw_cut=r.raw_cut,decision_cut=r.proposed,commit=by["69ace16"]["commit"],UTC=by["69ace16"]["UTC"]))
        if not len(z):thresholds.append(dict(arm=r.arm,year=r.year,rule="original proposed only",decision_cut=r.original,
            commit=by["2e39d45"]["commit"],UTC=by["2e39d45"]["UTC"]))
    save(out,"threshold_history",thresholds)
    save(out,"grid_history",pd.concat(settings,ignore_index=True))
    base=json.loads(Path(I["candidate"]).read_text())
    for k in ("villar","fixed_phase","dropout","two_stage","prior","logit"):
        feats=base["final"]["features"]
        if k=="fixed_phase":feats=[b+"_"+v for b in "gr" for v in ("duration","rise","decline","peak_flux","fractional_rate_10","fractional_rate_30")]+["g_minus_r_"+str(j) for j in (0,10,30)]
        if k=="prior":feats=[]
        if k=="logit":feats=["peak0","peak1","span"]
        specs.append(dict(arm=k,commit=by[ARMS[k]]["commit"],UTC=by[ARMS[k]]["UTC"],features=" ".join(feats)))
    save(out,"rolling_inputs",specs)
    f=pd.DataFrame(rows)
    f["UTC"]=f.UTC.str[:10]
    f["commit"]=f.commit.str[:7]
    note="""# Supplement · Development decisions | Surya

The rolling classifier search tested three changes to ranking in a fixed sequence. Only training augmentation passed. Calibration had its own decision. A later threshold amendment followed the author's refusal to open the test. R0 adds diagnostics only. Decisions on the earlier historical panels are listed separately by stage and have no role in the rolling search.

This inventory covers recorded work in OANet 0.8 through c0f8660 plus the R0 registration. Dates refer to commits in UTC. The [machine ledger](decision_history.csv) also records local time, full hashes and original commit subjects. Rejected drafts, skipped slots and checks on previously seen panels have no extra votes in model selection. This inventory cannot account for unrecorded experiments outside the repository.

"""+md(f[["UTC","commit","stage","status","choice"]])+"""

## Reading the search records

For the rolling trees the finite grid combines 7 or 15 leaves with 80 or 160 boosting rounds. Use pooled inner AP, with smaller trees and fewer rounds breaking ties. The default was the smallest grid entry. In [the fold ledger](grid_history.csv), selected identifies the settings used to generate each held-out score. The two-stage arm used two fitted stages for one shared setting. Prior and logistic are single specifications. The 2019 records are diagnostic only. The proposed final tree settings are in the [original artifact](../../configs/final_model.json). The frozen H and B models were never retuned. Their fixed cuts are from the original configuration in the read-only archive, applied strictly to native scores. Their data are limited to the historical support mask.

[Exact feature names](rolling_inputs.csv) · [Original and revised cutoffs](threshold_history.csv) · [Historical features removed by split](../../results/ablation_features.csv) · [Numerical specification](../../preregistration/2026-12-20_numerical.md). In the threshold ledger, infinity means no calls. The last proposed year refers to threshold construction alone and has no test outcomes. Empirical recall and precision curve summaries were descriptive only. The standard AP criterion used a paired lower 95% bound above zero with a 99% sensitivity check. Platt required a negative upper bound for the Brier change and no observed increase in fixed-bin calibration error. Host features, GP features and a neural alternative were not added.

The full-development target was the approved historical selection rule. The matching and registry exclusions were diagnostics. R0 leaves that history intact. A subsequent change of endpoint would be prospective for the next development experiment only."""
    write(out/"development_paths.md",note)
    tex=[r"\section{Development decisions and analytic flexibility}",r"\label{app:developmentchoices}",
         r"The rolling comparison used three ordered ranking changes, one separate calibration decision and a later exploratory change to the operating point. Earlier historical panels were already seen. Only the rolling ranking steps could select a model. Dates are UTC. The electronic supplement gives all settings, feature names and threshold histories."]
    for row in rows:
        tex.append(r"\par\smallskip\noindent\texttt{"+row["commit"][:7]+"} "+row["UTC"][:10]+r" \textit{"+row["stage"]+" / "+row["status"]+"}. "+row["choice"])
    write(out/"development_paths.tex","\n".join(tex))
