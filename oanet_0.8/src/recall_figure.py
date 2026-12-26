"""Draw only saved development summaries."""
from common import run, OUT, ROOT
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def draw():
    t=pd.read_csv(OUT/"recall_calls.csv")
    t=t[t.scope.eq("primary")].set_index("policy").loc[["final_old","baseline_new","final_new"]]
    s=pd.read_csv(OUT/"recall_support.csv")
    s=s[s.scope.eq("primary")&s.band_support.ne("any")].sort_values("band_support")
    dark="#183348"; blue="#0072B2"; teal="#007C6C"; orange="#C65313"
    plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"text.color":dark,"axes.labelcolor":dark,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#ADBCC5",
        "xtick.color":dark,"ytick.color":dark,"ytick.major.size":0})
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.7))
    fig.subplots_adjust(left=.15,right=.97,top=.73,bottom=.24,wspace=.47)
    fig.text(.024,.916,"OANet 0.8   /   What the higher recall costs",fontsize=17,weight="bold")
    fig.text(.025,.84,f"Rolling development, 2020–23     •     {t.N.iloc[0]:,} objects, {t.Ibc.iloc[0]} Ibc     •     No final evaluation",fontsize=11)
    a,b=ax
    y=np.array([2,1,0])
    for name,col,offset,m in [("recall",blue,.135,"o"),("precision",teal,-.135,"s")]:
        x=t[name].to_numpy(); lo=t[name+"_low"].to_numpy(); hi=t[name+"_high"].to_numpy()
        a.errorbar(x,y+offset,xerr=np.array([x-lo,hi-x]),color=col,fmt=m,markersize=6,capsize=3,label=name.capitalize())
        for xv,hv,yv in zip(x,hi,y+offset):
            a.text(hv+.018,yv,f"{xv:.1%}",ha="left",va="center",color=col,fontsize=9)
    a.set_yticks(y,["Augmented\noriginal rule","Baseline\nrevised rule","Augmented\nrevised rule"])
    a.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    a.set_xticks([0,.2,.4,.6]); a.set_xlim(-.01,.79)
    a.legend(loc="upper left",bbox_to_anchor=(-.03,-.15),ncol=2,frameon=False,fontsize=9)
    a.set_title("Detection and precision",loc="left",weight="bold",pad=12)
    b.barh(y,s.TP,color=blue,label="Ibc",height=.52)
    b.barh(y,s.FP,left=s.TP,color=orange,label="False calls",height=.52)
    for yp,r in zip(y,s.itertuples()):
        b.text(r.calls+7,yp,f"{r.TP} + {r.FP}",va="center",fontsize=9)
    b.set_yticks(y,["Neither band","One band","Both bands"])
    b.set_xlim(0,s.calls.max()*1.25)
    b.legend(loc="upper left",bbox_to_anchor=(-.03,-.15),ncol=2,frameon=False,fontsize=9)
    b.set_title("Revised calls by successful band fits",loc="left",weight="bold",pad=12)
    for w in ax:
        w.set_ylim(-.55,2.55)
        w.grid(axis="x",alpha=.24);w.set_axisbelow(True)
    fig.text(.025,.035,"Whiskers give Wilson 95% intervals. The revised rule targets half of the prior year’s eligible Ibc and includes tied scores.",fontsize=9)
    fig.savefig(ROOT/"figures/recall_development.pdf",metadata={"Author":"Surya","CreationDate":None,"ModDate":None})
    fig.savefig(ROOT/"figures/recall_development.png",dpi=125)
    plt.close(fig)
if __name__=="__main__":
    with run(6,"6.7e-figure","results/recall_calls.csv"):draw()
