"""Read-only matched analysis figures."""
from work import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
ink="#142f43";teal="#006e72";orange="#b04c21";blue="#3a679f"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,"axes.labelcolor":ink,
 "axes.titlecolor":ink,"axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#bac7d3",
 "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold","axes.titlepad":10,"axes.titlesize":12})
def bars(ax,rows,labs,lim):
    ax.axvline(0,ls="--",color=ink,lw=1)
    ax.set_xlim(*lim)
    ax.set_ylim(-.6,len(labs)-.4)
    ax.set_yticks(np.arange(len(labs))[::-1],labs)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="x",color="#dce6eb",lw=.6)
    ax.set_axisbelow(True)
    for i,z in enumerate(rows):
        for j,r in enumerate(z):
            y=len(labs)-1-i+(.13 if j==0 else -.13)
            c=[teal,blue][j]
            ax.plot([r.low,r.high],[y,y],color=c,lw=2.6,solid_capstyle="round")
            ax.plot(r.value,y,"o",ms=7,color=c,mec="white")
    ax.set_xlabel("Change in average precision",labelpad=8)
def execute(out):
    f=OUT/"sensitivity"
    y=read(f,"years").query("population=='matched'").set_index(["scenario","endpoint"])
    h=read(OUT/"multiplicity","holm").query("model=='B'").set_index("endpoint")
    a=read(OUT/"explanation","ablation").set_index(["feature","group"])
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,6.5))
    fig.subplots_adjust(left=.135,right=.965,bottom=.275,top=.753,wspace=.48)
    fig.text(.048,.929,"B’s matched gain depends on how uncertainty is assessed",size=18,weight="bold")
    fig.text(.048,.86,"2020–23 development   /   397 parents, 51 Ibc   /   10 review slots per season   /   2,000 paired parent draws")
    ax.set_title("B versus the original ranking",loc="left")
    scenarios=["all","holm"]+["omit_"+str(k) for k in YEARS]
    bars(ax,[[h.loc[ep] if case=="holm" else y.loc[(case,ep)] for ep in ["primary","pooled"]] for case in scenarios],
         ["Registered","Holm adjusted"]+["Omit "+str(k) for k in YEARS],(-.06,.232))
    bx.set_title("B minus diagnostic feature omission",loc="left")
    bars(bx,[[a.loc[(key,ep)] for ep in ["primary","all"]] for key in D["features"]],
             ["Detections","Epochs","Time span","Brightest mag","Brightest day"],(-.065,.16))
    bx.set_xticks([-.05,0,.05,.10,.15])
    for b in [ax,bx]:b.xaxis.set_major_formatter("{x:.2f}")
    fig.legend([Line2D([],[],color=c,lw=3) for c in (teal,blue)],["Registry-stratified","Pooled"],
               loc="lower left",bbox_to_anchor=(.04,.095),frameon=False,ncol=2)
    fig.text(.048,.04,"Lines show 95% intervals. The Holm row accounts for testing A and B against the original. Omitting a year removes its validation rows only.\n"
             "Each feature check removes the g and r measurements together. Detection counts and epoch counts coincide in this sample.",fontsize=9.5)
    fig.savefig(out/"robustness.png",dpi=128)
    plt.close(fig)
    rel=read(f,"reliability").query("output=='platt'")
    fig,axs=plt.subplots(1,2,figsize=(12,5.6))
    fig.subplots_adjust(left=.091,right=.97,top=.71,bottom=.25,wspace=.23)
    fig.text(.047,.921,"Few high-probability predictions support either calibration curve",fontsize=16,weight="bold")
    fig.text(.047,.85,"B   /   Matched out-of-fold Platt probabilities   /   Numbers alongside the points are counts per occupied bin")
    for ax,group,description,c in zip(axs,["failed","fitted"],["Any failure · 193 parents, 26 Ibc","Both fitted · 204 parents, 25 Ibc"],[orange,teal]):
        ax.set_title(description,loc="left")
        ax.set(xlim=(-.025,1),ylim=(-.055,1.065),xlabel="Mean predicted probability")
        ax.set_axisbelow(True);ax.grid(color="#dbe3e8",lw=.6)
        ax.plot([0,1],[0,1],color=ink,ls=":",lw=1)
        for axis in (ax.xaxis,ax.yaxis):axis.set_major_formatter(PercentFormatter(1,0))
        for r in rel[(rel.group==group)&rel.n.gt(0)].itertuples():
            ax.plot([r.mean,r.mean],[r.low,r.high],lw=1.5,color=c)
            ax.scatter(r.mean,r.observed,s=32,color=c,zorder=3)
            ax.annotate(str(r.n),(r.mean,r.observed),xytext=(6,1),textcoords="offset points",fontsize=9,color=ink,
                        bbox=dict(facecolor="white",edgecolor="none",pad=.5))
    axs[0].set_ylabel("Observed Ibc frequency")
    fig.text(.047,.065,"Vertical lines give pointwise 95% Wilson intervals for observed frequency. The dotted line indicates perfect agreement.\n"
            "Among failed fits only six forecasts reach 30%. No forecast reaches 70% in that group. Empty bins carry no evidence.",fontsize=9.5)
    fig.savefig(out/"calibration.png",dpi=125)
    plt.close(fig)
if __name__=="__main__":
    with run("figures") as out:execute(out)
