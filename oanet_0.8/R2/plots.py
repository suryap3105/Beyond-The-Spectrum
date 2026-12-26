"""Presentation of locked matched results only."""
from diagnostics import load_arms,MODELS
from experiment import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
ink="#152c46";teal="#006f73";orange="#b24514";blue="#356090"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,"axes.labelcolor":ink,
 "axes.titlecolor":ink,"axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#bac7d3",
 "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold","axes.titlepad":10,"axes.titlesize":11})
def execute(out):
    l=OUT/"ladder";d=OUT/"diagnostics"
    stats=read(l,"AP").query("population=='matched' and fold=='pooled' and metric=='difference'")
    budget=read(d,"budget").query("population=='matched' and fold=='pooled'")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.9))
    fig.subplots_adjust(left=.14,bottom=.26,top=.74,right=.964,wspace=.48)
    fig.text(.052,.938,"Only B passed both ranking tests",fontsize=18,weight="bold")
    fig.text(.052,.875,"2020–23 matched development   /   397 parents, 51 Ibc   /   10 review slots per season",fontsize=11)
    ax.set_title("Change in average precision",loc="left")
    ax.axvline(0,color=ink,ls=":",lw=1.1)
    for i,m in enumerate("ABC"):
        for j,c in enumerate([teal,blue]):
            row=stats[(stats.model==m)&(stats.analysis==["primary","pooled"][j])].iloc[0]
            y=2-i+(.105 if not j else -.105)
            ax.plot([row.low99,row.high99],[y,y],color=c,lw=1,alpha=.75)
            ax.plot([row.low,row.high],[y,y],color=c,lw=4,solid_capstyle="round")
            ax.plot(row.value,y,"o",color=c,mec="white",ms=8)
    ax.set_yticks([2,1,0],["A vs original","B vs original","C vs B"])
    ax.set_ylim(-.38,2.38)
    ax.set_xlim(-.30,.25)
    ax.set_xlabel("Paired AP difference",labelpad=7)
    for a in (ax,bx):
        a.tick_params(length=0,pad=7)
        a.set_axisbelow(True)
        a.grid(axis="x",lw=.7,color="#e5ebf1")
    ax.legend([Line2D([],[],color=c,lw=4) for c in [teal,blue]],["Stratified","Pooled"],frameon=False,ncol=2,
              loc="upper left",bbox_to_anchor=(-.04,-.21))
    bx.set_title("Ibc in the seasonal review lists",loc="left")
    for i,m in enumerate(MODELS):
        left=0
        for group,c in [("failed",orange),("fitted",teal)]:
            tp=budget[(budget.model==m)&(budget.group==group)].TP.iloc[0]
            bx.barh(3-i,tp,left=left,height=.55,color=c)
            if tp:bx.text(left+tp/2,3-i,str(tp),ha="center",va="center",weight="bold",color="white")
            left+=tp
        n=budget[(budget.model==m)&(budget.group=="all")].reviewed.iloc[0]
        bx.text(left+.45,3-i,f"{left}/{n}",va="center")
    bx.set_yticks([3,2,1,0],["Original","A","B","C"])
    bx.set_xticks([0,5,10,15,20])
    bx.set_xlim(0,21)
    bx.set_xlabel("Ibc found across four seasons",labelpad=7)
    bx.legend([Line2D([],[],color=c,lw=6) for c in [orange,teal]],["Any failed fit","Both fitted"],frameon=False,ncol=2,
              loc="upper left",bbox_to_anchor=(-.04,-.21))
    fig.text(.052,.035,"Thick lines show 95% paired intervals, thin lines 99%. Bar labels give Ibc found / reviews. C also leaves 193 referrals unresolved.",fontsize=9.5)
    fig.savefig(out/"comparison.png",dpi=135)
    plt.close(fig)
    h=read(d,"reliability").query("population=='matched' and fold=='pooled'")
    arms=load_arms(l)
    fig,axs=plt.subplots(3,4,figsize=(14,9))
    fig.subplots_adjust(left=.09,right=.97,top=.804,bottom=.13,wspace=.28,hspace=.41)
    fig.text(.048,.94,"Probability calibration by fit status",weight="bold",fontsize=18)
    fig.text(.048,.891,"Matched development   /   193 parents with a failed fit, 26 Ibc   /   204 parents with two successful fits, 25 Ibc")
    for i,m in enumerate(MODELS):
        s=arms[m]
        z=s[s.fold.ge(2020)&s.unmatched_exact&s.covered]
        for j,group in enumerate(["failed","fitted","distribution"]):
            ax=axs[j,i]
            if j==0:ax.set_title("Original" if not i else "Variant "+m)
            if not i:ax.set_ylabel(["Any failed fit\nObserved Ibc","Both fitted\nObserved Ibc","Raw score\nCumulative share"][j])
            ax.set_xlim(-.025,1.025);ax.set_ylim(-.025,1.025)
            ax.set_xticks([0,.25,.5,.75,1])
            ax.set_yticks([0,.25,.5,.75,1])
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            ax.tick_params(length=0,labelsize=8)
            ax.set_axisbelow(True);ax.grid(color="#e0e8ed",lw=.55)
            if j==2:
                for g,c in [(z[z.bands.lt(2)],orange),(z[z.bands.eq(2)],teal)]:
                    if len(g):
                        ax.step(np.r_[0,np.sort(g.raw),1],np.r_[0,np.arange(1,len(g)+1)/len(g),1],where="post",color=c,lw=1.8)
                continue
            if i==3 and j==0:
                ax.text(.5,.52,"Abstained on all 193\nNo probabilities",ha="center",va="center")
                continue
            ax.plot([0,1],[0,1],ls=":",lw=1,color=ink)
            for kind,c,symbol in [("raw",blue,"s"),("platt",orange,"o")]:
                a=h[(h.model==m)&(h.group==group)&(h.output==kind)&h.n.gt(0)]
                ax.errorbar(a["mean"],a.observed,yerr=np.maximum(0,np.array([a.observed-a.low,a.high-a.observed])),
                    fmt=symbol,ms=4,mec="white",mew=.5,color=c,elinewidth=.9,capsize=2,alpha=.9)
    fig.text(.048,.062,"Top rows show mean predicted probability versus observed Ibc frequency in ten bins. Blue squares show raw scores, orange circles show Platt. Lines give 95% Wilson limits.",fontsize=9)
    fig.text(.048,.032,"Bottom row shows the share at or below each raw score. Orange denotes any failure and teal denotes two successful fits. C uses the retained ranking on fitted objects only.",fontsize=9)
    fig.savefig(out/"reliability.png",dpi=125)
    plt.close(fig)
if __name__=="__main__":
    with run("figures") as out:execute(out)
