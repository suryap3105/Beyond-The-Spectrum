"""Publish decision tables only after inference reconstruction and the band check."""
from common7 import *
from reserve7 import FIRST

def date(mjd):
    return str((pd.Timestamp("1858-11-17")+pd.Timedelta(days=float(mjd))).date())

def qualification():
    screen=read(T/"screen.csv")
    later=read(T/"outcomes.csv")
    latest=max(screen.trigger.max(),read(Q/"sensitivity/panel.csv").trigger.max())
    end=61375
    assert latest+90>=end and latest<end
    status=[]
    for subset in ["all","earlier","2026"]:
        q=later if subset=="all" else later[later.panel.eq(subset)]
        for complete in [False,True]:
            v=q[q.full90.eq(complete)]
            status.append(dict(panel=subset,full90=complete,n=len(v),known=int(v.truth.isin(["II","Ia","Ibc"]).sum()),
                Ibc=sum(v.truth=="Ibc"),ordinary=sum(v.branch.isin(["Ib","Ic"])),unresolved=sum(v.truth=="unresolved")))
    save(status,"later_coverage.csv")
    assert (later.truth=="unresolved").sum()==900 and len(later)==962
    assert (later.truth=="Ibc").sum()==4 and not later.loc[later.truth=="Ibc","full90"].any()
    lines=["# Frozen-threshold validation","",
        "**Blind evaluation pending. Zero new eligible parents were available.** No independent estimate or qualification decision can be inferred from an empty reserve.",
        "",f"The last inspected trigger is MJD {latest:.5f} ({date(latest)}). A subsequent trigger needs 90 days of follow-up, ending after {date(latest+90)} at that time of day. Only {end-latest:.2f} days remain before the protected boundary on {date(end)}. No strictly newer, mature trigger fits in that interval. The planned protected window and its follow-up were excluded. No protected outcomes were used.",
        "", "## Already inspected data","",
        "The 1,143-parent chronological comparison and 41 type-selected additions are historical diagnostics. The additional 962 screened parents contain 900 unresolved outcomes, 58 known negatives and four known Ibc. All four Ibc have incomplete follow-up. The following rows are a coverage audit. The two calendar subsets partition the total by the archive's peak-date designation.",
        "", "| Panel | Complete 90 days | Total | Known | Ibc | Ordinary Ib/Ic | Unresolved |","|---|---|---:|---:|---:|---:|---:|"]
    for r in status:
        lines.append("| "+" | ".join(str(n) for n in r.values())+" |")
    z=pd.read_csv(O/"comparison.csv")
    lines+=["","## Historical fixed decisions, TP / FP","",
            "| Panel | Budget | A | B | C | D |","|---|---|---:|---:|---:|---:|"]
    for panel in ["chronological","enriched","later_known"]:
        for b in CAP:
            q=z.query("panel==@panel and budget==@b and aggregation=='primary' and rule=='fixed' and policy=='standalone'").set_index("model")
            lines.append(f"| {panel} | {b} | "+" | ".join(f"{q.at[m,'TP']} / {q.at[m,'FP']}" for m in "ABCD")+" |")
    lines+=["","The later_known rows are descriptive, conditional on resolution and partial follow-up. Unresolved parents remain in the score ledger. They contribute to neither class count.",
            "","## Reserved replication","",
            f"The independent workflow requires a future event-first window starting no earlier than {date(FIRST)}, following the existing protected period and review lag. It uses all five unseen rotations as the primary replication and the preassigned single rotation as sensitivity. The thresholds were learned on 295 negatives with one rotation per parent. This scale mismatch is retained for exact replication. Any recalibration needs separate, unseen cut parents and a new protocol.",
            "","Predictions and input identities must be locked before any label attachment. The independent minimum remains 100 spectroscopic Ibc, with predeclared ordinary Ib and Ic minima, representative negatives, complete ascertainment and external review. Neither training draws nor previously inspected parents count toward it. No registration has been initiated.",
            "","[Procedure](../reserve.md) · [Coverage](later_coverage.csv) · [All frozen cutoffs](cuts.json) · [Historical replay](inference_replay.csv)"]
    note("\n".join(lines),"frozen_threshold_validation_report.md")

def run():
    check(O/"inference_lock.json")
    qualification()
    metrics=pd.read_csv(O/"comparison.csv").query("aggregation=='primary' and budget!='native'")
    ci=pd.read_csv(O/"paired_intervals.csv")
    def result(panel,budget,arm,policy,rule):
        d=metrics.query("panel==@panel and budget==@budget and model==@arm and policy==@policy and rule==@rule")
        assert len(d)==1
        return d.iloc[0]
    def interval(panel,budget,arm,policy,rule,reference):
        d=ci.query("panel==@panel and budget==@budget and model==@arm and policy==@policy and rule==@rule and reference==@reference")
        assert len(d)==1
        return d.iloc[0]
    gates=[]
    for policy in ["standalone","protected"]:
        for b in CAP:
            for rule in ["rank","fixed"]:
                for m in "ABCD":
                    r=result("development",b,m,policy,rule)
                    later=result("chronological",b,m,policy,"fixed")
                    ref=result("chronological",b,"A","standalone","fixed")
                    conf=interval("development",b,m,policy,rule,"H_same")
                    keep_H=r.lost_vs_H_rank_binding==0
                    keep_B=r.lost_vs_B_rank_binding==0
                    target=r.TP>=15 and keep_B and r.FP<=10 and r.precision083>=.70
                    gates.append(dict(model=m,budget=b,policy=policy,rule=rule,TP=r.TP,FP=r.FP,
                        above12=r.TP>12,retain_H12=keep_H,retain_B15=keep_B,within10=r.FP<=10,PPV70=r.precision083>=.7,
                        deltaTP_low=conf.deltaTP_low,deltaTP_high=conf.deltaTP_high,positive_lower=conf.deltaTP_low>0,
                        full_target=target,diagnostic_fixed_TP_gain=later.TP-ref.TP,
                        diagnostic_fixed_FP_change=later.FP-ref.FP,diagnostic_fixed_improved=later.TP>ref.TP and later.FP<=ref.FP,
                        blind_improvement="untested",independent_qualified=False,advance=False))
    save(gates,"gates.csv")
    q=read(O/"event_transition.csv")
    x=read(O/"scores.csv").loc[q.index]
    y=q.truth.eq("Ibc").to_numpy()
    # Follow the same original alert identities through every ranking, including removals.
    track=q[["parent","truth","branch","transition","H_binding","candidate_binding","supported"]].copy()
    for arm in "ABCD":
        track[arm+"_score"]=x[arm]
        track[arm+"_rank"]=rankdata(-x[arm],method="min")
        for b in CAP:
            track[arm+"_"+b]=ranked(x[arm].values,y,b)
    track["C_offset"]=x.C-x.A
    track["D_offset"]=x.D-x.B
    save(track.reset_index(),"reranking.csv")
    counts=[]
    for arm in "ABCD":
        for b in CAP:
            call=track[arm+"_"+b].values
            orig=q.candidate_binding.values
            counts.append(dict(model=arm,budget=b,
                kept_B_TP=sum(call&y&orig),removed_B_TP=sum(~call&y&orig),added_TP=sum(call&y&~orig),
                kept_B_FP=sum(call&~y&orig),removed_B_FP=sum(~call&~y&orig),added_FP=sum(call&~y&~orig)))
    save(counts,"B_turnover.csv")
    d=counts[-3]
    assert d["model"]=="D" and d["budget"]=="strict"
    doc=["# V10.N+++++++ decision","",
         "**Keep H frozen and V11 closed.** No arm preserved B’s 15 detections with at most ten false alerts. No arm demonstrated a positive frozen-threshold detection gain on the historical chronological panel. Independent validation is pending.",
         "","## Development rankings","",
         "Each row uses the same 45 Ibc and 824 negatives. Strict, binding and secondary allow 10, 18 and 32 false alerts. The first excluded negative defines the boundary and ties at that score are excluded. Ranking uses evaluation outcomes, so these thresholds cannot be deployed. The precision column assumes 8.3% prevalence.",
         "","| Budget | Arm | TP / FP | H12 kept | B15 kept | Precision | ΔTP vs same-budget H, 95% interval |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for b in ["binding","strict","secondary"]:
        for m in "ABCD":
            r=result("development",b,m,"standalone","rank")
            c=interval("development",b,m,"standalone","rank","H_same")
            doc.append(f"| {b} | {m} | {r.TP} / {r.FP} | {12-int(r.lost_vs_H_rank_binding)} | {15-int(r.lost_vs_B_rank_binding)} | {r.precision083:.1%} | [{c.deltaTP_low:+g}, {c.deltaTP_high:+g}] |")
    dc=interval("development","strict","D","standalone","rank","B_same")
    doc+=["","A is H. B is the corrected half-strength balanced residual. C can increase H for supported near misses. D can decrease B for confusers. Each has its own negative cutoff. Raising scores can still displace a true detection under a fixed alert budget.",
          "",f"At ten FP, D kept {d['kept_B_TP']}/15 of B’s original detections, lost {d['removed_B_TP']} and added {d['added_TP']} different Ibc. It removed {d['removed_B_FP']}/18 original false alerts and admitted {d['added_FP']} new false alerts. Its TP change versus B at the same ten-FP cap was +3 [{dc.deltaTP_low:+g}, {dc.deltaTP_high:+g}]. This turnover explains why the net false-alert change alone is misleading.",
          "",f"At 15 TP and ten FP standardized precision would be {ppv(15/45,10/824):.2%}. Even the weakest score needed to retain all original 15 requires at least the following false-alert counts. These are retrospective lower bounds for a single scalar threshold, including ties.",
          "", "| Arm | Minimum FP for H12 | Minimum FP for B15 |","|---|---:|---:|"]
    costs=pd.read_csv(O/"retention_cost.csv").pivot(index="model",columns="retain",values="minimum_FP")
    for m in "ABCD":doc.append(f"| {m} | {costs.at[m,'H12']} | {costs.at[m,'B15']} |")
    doc+=["","## Initial protection and frozen operating points","",
          "Protection takes the union with every H alert, without using truth. The strict protected comparison keeps the binding H floor. It cannot meet the strict development cap because H already includes 18 false alerts. The table shows binding TP / FP. The native H policy in the CSV is a separate sensitivity with its original rotation-specific thresholds.",
          "","| Arm | Protected development rank | Development fixed | Chronological fixed | Chronological fixed ΔTP interval |","|---|---:|---:|---:|---:|"]
    for m in "ABCD":
        cells=[]
        for panel,policy,rule in [("development","protected","rank"),("development","standalone","fixed"),("chronological","standalone","fixed")]:
            t=result(panel,"binding",m,policy,rule)
            cells.append(f"{t.TP} / {t.FP}")
        c=interval("chronological","binding",m,"standalone","fixed","H_same")
        doc.append(f"| {m} | "+" | ".join(cells)+f" | [{c.deltaTP_low:+g}, {c.deltaTP_high:+g}] |")
    band=pd.read_csv(O/"band_comparison.csv").query("task=='Ibc vs II' and sample=='all' and control=='extra_gr'").iloc[0]
    doc+=["","Intervals are percentile limits from 2,000 paired resamples of unique parents within class. Ranking thresholds are recomputed in each draw. Frozen thresholds stay fixed. They condition on fitted scores, omit refitting uncertainty and are exploratory after previous model comparisons. A degenerate zero interval means no observed discordant positive calls. It cannot rule out future differences.",
          "",f"C left {sum(x.A==x.C)}/869 scores unchanged. D left {sum(x.B==x.D)}/869 unchanged. Both preserved all unsupported scores. Each training group used one unseen H rotation, four outer blocks and three internal folds for the B training covariate. No event list, date, host, subtype, redshift or later label entered the reranker. B’s observation support and missingness terms remain part of the frozen baseline.",
          "","## Independent information and next decision","",
          f"The separate matched i-band branch changed Ibc versus II AP by {band.AP_delta:+.3f} [{band.AP_low:+.3f}, {band.AP_high:+.3f}]. Each arm recovered {int(band.extra_i_TP)} Ibc at one FP. The comparison does not establish a gain.",
          "","Retain B as a historical benchmark. Neither learned adjustment warrants promotion or an expanded model on these cases. Before another transfer claim, use independent event-first calibration and test parents, consistent rotation aggregation, and measured support for ordinary Ib/Ic. Preserve the blind reserve. Do not optimize thresholds on the inspected chronological sample.",
          "","[Gate decisions](gates.csv) · [All comparisons](comparison.csv) · [Paired intervals](paired_intervals.csv) · [Event ranks](reranking.csv) · [Original B turnover](B_turnover.csv) · [Transfer](temporal_transfer_report.md) · [Validation](frozen_threshold_validation_report.md)"]
    note("\n".join(doc),"decision.md")
    seal("report_lock",[W/"report7.py",W/"reserve7.py",O/"inference_lock.json",T/"screen.csv",
         O/"decision.md",O/"gates.csv",O/"reranking.csv",O/"B_turnover.csv",O/"later_coverage.csv",
         O/"frozen_threshold_validation_report.md"])

if __name__=="__main__":run()
