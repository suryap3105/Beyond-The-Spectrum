from common import *
from fractions import Fraction
from itertools import product
from metrics import prop
import pandas as pd,re

def check():
    registered("preregistration/2026-12-20_referee_diagnostics.md")
    s=pd.read_csv(OUT/"selection.csv",float_precision="round_trip")
    s=s[s.panel.isin(["development","later"])].copy()
    s["FPR"]=[prop(fp,n-y) for fp,n,y in zip(s.false_calls,s.N,s.Ibc)]
    save(s[["arm","panel","cut","false_calls","FPR"]],"historical_fpr.csv")
    names=["SN Ic-BL","SN Ib/c","SN Ibn"]
    x=pd.read_csv(OUT/"ibc_labels.csv",index_col="literal").loc[names]
    a=list(map(int,x.development))
    b=list(map(int,x.later))
    tab=pd.read_csv(OUT/"shared_support.csv").query("arm=='B'").set_index("subset")
    h,n=map(int,tab.loc["early other","recall"].split()[0].split("/"))
    late,total=map(int,tab.loc["later other","recall"].split()[0].split("/"))
    assert n==sum(a) and total==sum(b) and min(a)>0
    tv=sum(abs(Fraction(i,n)-Fraction(j,total)) for i,j in zip(a,b))/2
    means=[sum(Fraction(v*w,m) for v,w,m in zip(counts,b,a)) for counts in product(*(range(i+1) for i in a)) if sum(counts)==h]
    assert all(abs(Fraction(h,n)-p/total)<=tv for p in means)
    phase=pd.read_csv(OUT/"errata_epochs.csv")
    for arm,g in phase.groupby("arm"):
        value=g.recall.str.split("/").str[0].astype(int)
        assert value.max()==value[g.condition=="pipeline"].iloc[0]
        for cell in g.paired_AP_change:
            lo,hi=map(float,re.findall(r"-?\d+\.\d+",cell)[1:])
            assert lo<=0<=hi
    result=dict(subtypes=names,early=a,later=b,detected_early=h,detected_later=late,
                lower_count=str(min(means)),upper_count=str(max(means)),max_redistribution=str(tv),
                denominator=total,timing_gain=False,all_timing_intervals_cover_zero=True)
    write(OUT/"mix_bound.json",json.dumps(result,indent=2))
    print(result,s[["arm","panel","FPR"]].to_string(index=False))
    count=pd.read_csv(OUT/"acceptance_checks.csv").set_index("check")
    sens=pd.read_csv(OUT/"holm_summary.csv").set_index("arm").loc["B"]
    census=json.loads((OUT/"dataset.json").read_text())
    receipt=json.loads(Path("preregistration/FINAL_LOCK.json").read_text())
    strict=receipt["parent_count"]-receipt["registry_only"]
    # Every registry-only match in this window was Ibc. Confirmed before partitioning.
    f=s.set_index(["arm","panel"])
    vals={k+"earlyFP":f.loc[(k,"development"),"FPR"] for k in "HB"}
    vals.update({k+"lateFP":f.loc[(k,"later"),"FPR"] for k in "HB"})
    vals.update({k+"cut":"%.6f"%f.loc[(k,"later"),"cut"] for k in "HB"})
    vals.update(reweight=str(tv),boundMin=min(means),boundMax=max(means),boundN=total,
        earlierMix="/".join(map(str,a)),laterMix="/".join(map(str,b)),failN=int(sens.trials-sens.pass_count),trialN=int(sens.trials),
        misfitSupport=count.at["pooled_misfit","failures"],fitN=count.at["few_visits","evaluable"],
        holdN=receipt["parent_count"],holdPos=receipt["Ibc"],devN=receipt["development_parents"],
        discardedN=receipt["discarded"],strictN=strict,strictPos=receipt["Ibc"]-receipt["registry_only"])
    assert int(vals["holdN"])+int(vals["devN"])+int(vals["discardedN"])==census["eligible"]
    write("paper/referee_numbers.tex","\n".join(r"\newcommand{\%s}{%s}"%(k,v) for k,v in vals.items()))

if __name__=="__main__":
    with run("writing","referee-diagnostics","preregistration/2026-12-20_referee_diagnostics.md"):
        check()
