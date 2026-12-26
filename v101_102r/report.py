"""Regenerate retrospective evidence and the closed V11 gate ledger."""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
R=P/'results'
def read(k):return pd.read_csv(R/(k+'.csv'),float_precision='round_trip')
def f(x):
    if pd.isna(x):return '—'
    if isinstance(x,str):return x
    if isinstance(x,(bool,np.bool_)):return 'Yes' if x else 'No'
    if int(x)==x:return f"{int(x):,}"
    return f"{x:.4f}"
def table(cols,rows):
    def line(row):return '| '+' | '.join(map(f,row))+' |'
    return '\n'.join([line(cols),line(['---']*len(cols)),*(line(r) for r in rows)])
def l(p,m=0):return f'lgb_{p}_{m:02}_flat'
def main():
    h=read('roster')
    hist=read('history')
    prior=read('common_history').query("group=='clean_original'").set_index('key')
    base=hist[hist.group=='original'].set_index("key")
    across=hist[hist.group=='original_sparse'].set_index('key')
    later=read('later').query("group=='enrolled'").set_index('key')
    extra=read("later").query("group=='extra'").set_index('key')
    p=read("paired");refit=read("refit_summary")
    eff=read('effects')
    chrono=read("chronology_refit")
    guard=read("chronological")
    stress=read("stresses");w=read("weights")
    lim=read("ranking_limits")
    b=base.loc[l('survey',3)]
    earlier=prior.loc['prior_600']
    rows=[]
    put=rows.append
    put("""# PHASE-ZTF V10.1R and V10.2R | What the corrections changed

16 December 2026 · [Methods and replay](README.md) · [Decisions](ROADMAP.md) · [Readiness](results/readiness.json) · [Previous study](../v105/REVIEW.md)""")
    allpass=int(base.passes.sum())
    put(f"""**{allpass} of {len(base)} policies cleared the eight development gates with complete support. Independent qualification remains closed.** The revised observer model scored {b.AP:.4f} average precision (AP) and detected {int(b.TP)} of {int(b.Ibc)} Ibc at {int(b.FP)} false positives. On the same parents, the earlier full-coverage V10.5 policy 600 had AP {earlier.AP:.4f} with {int(earlier.TP)} detections and {int(earlier.FP)} false positives.

## V10.1R | Which parents entered the study?

The starting cohort contained 4,596 parents including 267 Ibc. New sources flagged 136 previously accepted records including 22 Ibc for quarantine. The remaining original release and registry records have stronger date evidence than the repository-only additions. None of the latter count as independent evidence.""")
    sources=[]
    for name,g in h[h.clean].groupby("source"):
        sources.append([name,len(g),*(int((g.truth==c).sum()) for c in ['Ia','II','Ibc']),sum(~g.Q_D),sum(~g.Q_D&(g.truth=='Ibc')),g.has_proxy.sum()])
    put(table(["Evidence source","Parents","Ia","II","Ibc","Sparse","Sparse Ibc","Neighbour"],sources))
    put("""Of 658 previously undated cases, 447 matched the archived spectral catalogue and 25 had only table evidence. The other 186 remain excluded. Among 2,161 additional screened BTS candidates, 954 had eligible matched control evidence. A year-stratified draw requested 133 public light curves. All 133 were retrieved and 125 satisfied the quality and time limits. All 11 newly drawn II controls come from the 2024 peak stratum. The resulting pool of 5,057 has 265 Ibc, 88 of them sparse. Inclusion probabilities of the original sources remain unknown. A missing observation or a failure to locate a record is not a negative class label.

[Frame](results/sampling_frame.csv) · [Request probabilities](results/requests.csv) · [Quarantine](results/conflicts.csv) · [Source and timing](results/timing.csv) · [Overlap](results/overlap.csv)

### Full-size, same-parent comparison

All rows below use 4,337 clean original parents, including 173 Ibc. The 60% recall target requires 104 detections. Low measures recall at 2% FPR on the ranking. P₈.₃ is precision standardized to 8.3% prevalence. The additional sparse column measures AP on 789 clean original sparse parents, just 14 Ibc. A blank precision indicates zero positive calls. LightGBM is the default learner. Rows with no feature qualifier use only g/r.""")
    data=[]
    for key,label in [('prior_600','V10.5 control'),*[(l(pop),pop) for pop in json.loads((P/'design.json').read_text())['populations']],(l('survey',3),'survey + observer'),('lgb_survey_03_direct','observer direct'),('extra_survey_03_flat','observer Extra Trees')]:
        r=prior.loc[key]
        data.append([label,r.AP,r.low,r.TP,r.FP,r.recall,r.precision_083,r.balanced,r.gates,across.loc[key,'AP'] if key in across.index else None])
    put(table(['Policy','AP','Low','TP','FP','Recall','P₈.₃','Balanced loss','Gates','Sparse AP'],data))
    put("The V10.5 reference retains the old training and calibration records. Both releases use the same evaluation parents in this table. Changes relative to the reference include quarantine and training differences. Use the paired comparisons within the corrected design to isolate individual interventions.")
    paired=[]
    for v in p.query("metric=='AP'").itertuples():
        q=refit[(refit.before==v.before)&(refit.after==v.after)&(refit.metric=='AP')].iloc[0]
        paired.append([v.before,v.after,v.delta,v.lower,v.upper,q['median'],q.positive])
    put(table(["Baseline","Comparison","ΔAP","99% lower","99% upper","Median refit ΔAP","Positive refits / 25"],paired))
    put("""The intervals pair the same 1,000 class-stratified parent resamples and control the five AP comparisons together. They condition on the saved predictions. The 25 complete refits also change the fitted models, calibration, threshold, test parents and seed. Their positive counts describe stability across rotating folds. They are not independent trials.

[All populations](results/history.csv) · [Prior scores on common support](results/common_history.csv) · [Intervals](results/paired.csv) · [Refit variation](results/refit_summary.csv)

### Information available for weighting""")
    summary=[]
    for pop,g in w.query('well==-1').groupby("population"):
        z=g[g.label=='Ibc']
        summary.append([pop,z.n.mean(),z.effective.mean(),g.clipped_request.mean()*3,
               g.nights_smd.abs().mean(),g.era_smd.abs().mean(),g.has_proxy_smd.abs().mean()])
    put(table(['Population','Training Ibc','Ibc effective n','Clipped per fit','Nights Δ','Era Δ','Context Δ'],summary))
    put("""Values are averages across folds. Covariate differences are absolute standardized differences relative to the corresponding original class. Restoring the quality distribution can reduce the effective number of rare examples. Matching also loses support where comparable controls cannot be found.

## V10.2R | Which measurements helped?

Distance and neighbour inputs in this section are historical sensitivity tests. Individual redshift and host receipt times are missing. There are 4,993 historical redshift values with a catalogue bound and 1,931 accepted nearest-source proxies. By 90 days from the first retained positive detection the bound was early enough for only three redshifts, none for Ibc, and zero neighbour proxies. Do not count a spectroscopic measurement as an independently available predictor.""")
    put(table(['Survey-weighted input','AP','Low','TP','FP','P₈.₃','Gates'],[
        [title]+[base.loc[l('survey',n),col] for col in ['AP','low','TP','FP','precision_083','gates']]
        for n,title in [(0,'g/r'),(1,'+ observer shape'),(2,'+ scatter'),(3,'+ shape and scatter'),(16,'+ distance only'),(17,'+ luminosity only'),(4,'+ distance and luminosity'),(8,'+ neighbour'),(15,'+ all four groups')]]))
    put('Average on-minus-off AP effects across the 16 masks use full-size models in every rotation. Bounds below are exploratory, conditional 95% parent intervals. Joint effects can differ from the individual comparisons above.')
    put(table(['Group','ΔAP','Lower','Upper'],[[z.factors,z.delta,z.lower,z.upper] for z in eff.query("metric=='AP' and order==1").itertuples()]))
    put("""Of 88 sparse Ibc, 32 support peak colour, 15 support a 15-day r decline, one supports g first light and six support r first light. The masks explicitly retain missing values. Dense features cannot help most sparse parents directly with this coverage.

[All interactions](results/effects.csv) · [Input support by class](results/availability.csv) · [Timing](results/timing.csv)

### Observation changes and temporal checks""")
    a=stress[stress.group=='original']
    lookup=a.set_index(['test','mask'])
    put(table(['Challenge','Observer AP','Observer TP','Fallback AP','Fallback TP','Fallback Ibc supported'],[
       [key,lookup.loc[(key,'3'),'AP'],lookup.loc[(key,'3'),'TP'],lookup.loc[(key,'fallback'),'AP'],
        lookup.loc[(key,'fallback'),'TP'],lookup.loc[(key,'fallback'),'supported_Ibc']] for key in a.test.unique()]))
    put("""The fallback combines separately fitted models depending on which archival inputs remain. When a channel disappears it switches to a smaller subset. Stress tests can change support. The table below refits from scratch after excluding objects for which a historical label or spectral record predates the first retained visit. Both windows count unsupported parents as missed opportunities.""")
    put(table(['Window','Population','Mask','Parents','Ibc','TP','FP','AP','Low','Gates'],[
        [z.test,z.population,z.mask,z.enrolled,z.Ibc,z.TP,z.FP,z.AP,z.low,z.gates] for z in chrono.query("group=='original'").itertuples()]))
    put("A separate time-ordered comparison requires the training visits and label evidence to precede a fixed cutoff. It evaluates previously unseen later observations from the same selected archive. The small samples and enrichment limit comparisons with the original cohort.")
    put(table(['MJD','Population','Mask','Training','Test','Ibc','TP','FP','AP','Gates'],[
        [z.cutoff,z.population,z.mask,z.ntrain,z.enrolled,z.Ibc,z.TP,z.FP,z.AP,z.gates] for z in guard.itertuples()]))
    put("""[Stress results](results/stresses.csv) · [Chronology refits](results/chronology_refit.csv) · [Ordered comparison](results/chronological.csv)

## Sealed retrospective stress test

The 2,005 supervised parents include 116 Ibc. Of 1,953 supported parents, 761 including 61 Ibc fall outside F0. The original archive was already inspected. These outcomes contribute no independent qualification events. The old V10.2 comparison uses previously stored metadata with unverified timing. Recall counts unsupported cases as misses. Probability metrics use supported parents.""")
    put(table(['Policy','Scored','TP','FP','Recall','P₈.₃','AP','Low','Extra TP','Gates'],[
         [key,v.supported,v.TP,v.FP,v.recall,v.precision_083,v.AP,v.low,extra.loc[key,'TP'] if key in extra.index else None,v.gates]
         for key,v in later.iterrows() if key!='V102']))
    put("""[Later archive](results/later.csv) · [Paired common support](results/common_support.csv) · [Subtypes](results/subtypes.csv)

## Distance to V11""")
    strict=base.loc[[k for k in base.index if int(k.split('_')[-2])<4]]
    ok=strict[(strict.FPR<=.04)&(strict.precision_083>=.70)]
    front=lim[(lim.key.isin(strict.index))&(lim.scope=='flexible')]
    limit=int(front.TP_under_both.max())
    n=int(ok.TP.max()) if len(ok) else 0
    put(f"""Of {len(strict)} policies using only observer information, {len(ok)} met the standardized precision and 4% FPR limits. The largest detection count among those policies was {n} of 173. A deliberately optimistic historical answer-aware calculation with separate cutoffs by fold and quality found at most {limit} under the same two limits. The target is 104. This upper bound applies to the fixed rankings tested here. No thresholds from this calculation are used in prediction.""")
    metrics=[("recall",.6,1),("precision_083",.70,1),("AP",.65,1),("macro_F1",.8,1),("loss",.6,-1),("balanced",.65,-1),("FPR",.04,-1),("low",.6,1)]
    put(table(['Gate','Target','Observer comparison','Best across observer policies','Policies passing'],[
        [key,('≥ ' if d>0 else '≤ ')+str(t),b[key],strict[key].max() if d>0 else strict[key].min(),sum((strict[key]-t)*d>=0)] for key,t,d in metrics]))
    put("""Separate extrema cannot be combined into one qualifying model. See the [cutoff analysis](results/ranking_limits.csv) and [decision record](ROADMAP.md). The independent sample requires 100 eligible Ibc and valid registration, identities, timing and paired loss evidence. No V11 outcomes were opened.""")
    state=dict(version="V10.1R/V10.2R",open_V11=False,prospectively_registered_here=False,new_independent_Ibc=0,minimum=100,paired_V97_upper=None,
      historical_numeric_pass=allpass,observer_numeric_pass=int(strict.passes.sum()),best_fitted_tp_at_both_limits=n,
      optimistic_tp_at_both_limits=limit,required_tp=104,verified_individual_z_or_host_receipts=0,
      new_snapshot_evidence=472,extra_usable_controls=125,quarantined=136,advancing_policy=None,
      reason="No independent timing, registered outcome set or qualification evidence supplied by this study.")
    (R/"readiness.json").write_text(json.dumps(state,indent=2,allow_nan=False),encoding="utf-8")
    (P/"REVIEW.md").write_text("\n\n".join(rows)+"\n",encoding='utf-8',newline='\n')
    print(json.dumps(state,indent=1))
if __name__=='__main__':main()
