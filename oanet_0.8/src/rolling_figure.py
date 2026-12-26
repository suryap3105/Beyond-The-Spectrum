"""Rolling validation and change estimates for the approved development comparison."""
from approved import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from metrics import fmt
def plot():
    parts=[]
    for key in ["baseline","fixed_phase","dropout","two_stage"]:
        m=pd.read_csv(OUT/(key+"_metrics.csv"))
        filt=m.metric.eq("AP")
        if key!="baseline":filt&=m.arm.eq(key)
        parts.append(m[filt])
    a=pd.concat(parts)
    save(a,"ranking_summary.csv")
    x=a[a.comparison.eq("estimate")&a.group.isin(["2020","2021","2022","2023"])]
    y=a[a.group.eq("primary")&a.comparison.ne("estimate")&a.arm.isin(["fixed_phase","dropout","two_stage"])].copy()
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(9.1,3.35),layout="constrained")
    for arm,color,marker,name,offset in [("villar","#0072B2","o","Villar baseline",-.075),("dropout","#D55E00","s","Augmented",.075)]:
        s=x[x.arm.eq(arm)]
        left.errorbar(s.group.astype(int)+offset,s.value,yerr=[s.value-s.low,s.high-s.value],color=color,capsize=3,marker=marker,ms=4,lw=1.25,label=name)
    left.set(xticks=[2020,2021,2022,2023],xlabel="Validation peak year",ylabel="Average precision",title="Rolling validation")
    left.set_ylim(bottom=0)
    left.legend(loc="upper left",frameon=False)
    right.axvline(0,ls="--",lw=1,c="#666666")
    for j,v in enumerate(y.itertuples()):
        color="#D55E00" if v.low>0 else "#455C6D"
        right.plot([v.low99,v.high99],[j,j],lw=1,c=color)
        right.plot([v.low,v.high],[j,j],lw=4,c=color,solid_capstyle="round")
        right.scatter(v.value,j,color=color,edgecolors="white",s=40,zorder=3)
    right.set(yticks=np.arange(3),yticklabels=["Fixed phase","Augmentation","Two stages"],ylim=(2.7,-.7),
              xlabel="Change in average precision",title="Paired change from incumbent")
    for ax in [left,right]:
        ax.grid(axis="y",color="#d2d9dc",lw=.6)
        ax.set_axisbelow(True)
    fig.savefig(ROOT/"figures/rolling.pdf",metadata={"Author":"Surya","CreationDate":None,"ModDate":None})
    plt.close(fig)
    print(y[["arm","summary"]].to_string(index=False))

if __name__=="__main__":
    approved()
    with run("writing","rolling-figure",PLAN):plot()
