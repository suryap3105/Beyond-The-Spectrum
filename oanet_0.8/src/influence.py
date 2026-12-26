"""Reapply the original family correction after deleting the same parent in both arms."""
from phase1 import load
from common import *
from metrics import newcombe
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

def influence():
    registered("preregistration/2026-12-20_historical.md")
    d,l,_=load()
    m=pd.concat([d.assign(period="earlier"),l.assign(period="later")])
    m=m[m.truth=="Ibc"][["parent","period"]]
    scores=pd.read_csv(ARCH/"predictions/scores.csv",index_col="oid",float_precision="round_trip")
    cuts=json.loads((ARCH/"configuration/thresholds.json").read_text())
    for code,arm in zip("AB","HB"):
        m[arm]=scores.loc[m.index,code].gt(cuts[code]["binding"])
    details=[]
    for oid in m.index:
        t=m.drop(oid)
        subset=[]
        for arm in ["H","B"]:
            x,n,y,z=[int(k) for period in ["earlier","later"] for k in t.loc[t.period==period,arm].agg(["sum","size"])]
            p=fisher_exact([[x,n-x],[y,z-y]]).pvalue
            low,high=newcombe(x,n,y,z)
            subset.append(dict(arm=arm,excluded=oid,period=m.at[oid,"period"],detected=m.at[oid,arm],p=p,
                            difference=x/n-y/z,lower=low,upper=high))
        for row,adjusted in zip(subset,multipletests([item["p"] for item in subset],method="holm")[1]):
            details.append({**row,"adjusted":adjusted,"passes":adjusted<.05 and row["lower"]>0})
    a=pd.DataFrame(details)
    save(a,"holm_deletions.csv")
    b=a.groupby("arm").agg(trials=("excluded","size"),pass_count=("passes","sum"),minimum=("adjusted","min"),
                maximum=("adjusted","max"),smallest_lower=("lower","min"))
    save(b,"holm_summary.csv",True)
    print(b)
if __name__=="__main__":
    with run(0,"joint-influence","preregistration/2026-12-20_historical.md"):
        influence()
