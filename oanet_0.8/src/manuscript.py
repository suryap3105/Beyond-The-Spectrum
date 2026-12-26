"""Numbers for the historical working draft, from saved result tables only."""
from common import *
import pandas as pd
from metrics import fmt

def historical():
    def read(name):return pd.read_csv(OUT/(name+".csv"))
    e=read("errata_fisher").set_index("arm")
    m=read("selection_shift")
    p=read("period_auc").iloc[0]
    b=read("shared_support").query("arm=='B'").set_index("subset")
    h=read("holm_summary").set_index("arm").loc["B"]
    g=read("published").iloc[0]
    k=read("ks_exact").set_index("feature")
    profiles=read("acceptance_trials").status.value_counts()
    plans=read("prospective_windows").query("start==2024 and end==2025 and screen=='unmatched_exact'").iloc[0]
    stats=json.loads((OUT/"dataset.json").read_text())
    vals=dict(ordinaryEarly=m.share.iloc[0],ordinaryLate=m.share.iloc[1],area=fmt(p.auc,[p.low,p.high]),
        bEarly=e.loc["B","development"],bLate=e.loc["B","later"],pubRecall=g.recall,pubPrecision=g.precision,
        earlyN=int(p.earlier),lateN=int(p.later),mixP=r"$%.3f\times10^{-10}$"%(m.Fisher_p.iloc[0]*1e10),
        suppN=len(read("prior_supplement")),sharedEarly=b.loc["early other","recall"],sharedLate=b.loc["later other","recall"],
        bHolm="%.5f"%e.loc["B","Holm"],hHolm="%.5f"%e.loc["H","Holm"],bDelete="%.5f to %.5f"%(h.minimum,h.maximum),
        repN=int(p.valid),looRange="%.5f to %.5f"%(p.loo_min,p.loo_max),
        visitsA=int(k.loc["B_n","median_old"]),visitsB=int(k.loc["B_n","median_later"]),
        flagN=k.p_BH.lt(.05).sum(),testN=k.p.notna().sum(),phaseN=read("overlap").set_index("source").at["later","either"],
        sparseN=profiles.SPARSE,unstableN=profiles.UNSTABLE,misfitN=profiles.MISFIT,usableN=stats["eligible"],ibcN=stats["Ibc"],
        registryN=plans.only_registry)
    extrema=read("errata_epochs").recall
    vals.update(phaseLow=extrema.min(),phaseHigh=extrema.max())
    def words(s):
        count,rest=s.split(" ",1)
        return count.replace("/"," of ")+" ("+rest+")"
    for name in ["ordinaryEarly","ordinaryLate","bEarly","bLate","pubRecall","pubPrecision","sharedEarly","sharedLate","phaseLow","phaseHigh"]:
        vals[name]=words(vals[name])
    vals["recoveryRows"]="\n".join(f"{key} & {row.development} & {row.later} & {row.difference} & {row.Holm:.5f}"+r"\\" for key,row in e.iterrows())
    a=read("ablation").pivot(index="model",columns="panel",values="delta")
    vals["dropRows"]="\n".join(f"{n} & "+a.loc["drop"+str(n),"development"]+" & "+a.loc["drop"+str(n),"later"]+r"\\" for n in (5,10,20))
    write("paper/quantities.tex","\n".join(r"\newcommand{\%s}{%s}"%(key,value) for key,value in vals.items()))
    summary=read("holm_summary")
    write(OUT/"influence.md",f"""# Joint deletion check for the 0.7.4 correction | Surya

Delete each positive once, from both classifiers simultaneously. Recompute Fisher probabilities, Holm adjustment across both classifiers, and the independent Wilson difference limits. A pass requires adjusted p below 0.05 and a positive lower 95% bound for earlier minus later recall. The adjusted probability extrema below are not confidence limits.

{md(summary.round(7))}

B passes on the full sample. The decision can change upon deleting one event. H is inconclusive on the full sample. Reversals are sensitivity diagnostics, never new confirmatory tests. The [deletion record](holm_deletions.csv) identifies the influential objects.
""")
if __name__=="__main__":
    with run("writing","historical-sections"):
        historical()
    if "--pdf" in sys.argv:
        with run("writing","historical-pdf","paper/historical.tex"):
            subprocess.run(["tectonic","--only-cached","--untrusted","--keep-logs","paper/historical.tex"],check=True)
