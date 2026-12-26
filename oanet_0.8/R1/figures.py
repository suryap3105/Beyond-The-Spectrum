"""R1 plots use only saved development curves and count-based simulations."""
from base import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MultipleLocator
from matplotlib.lines import Line2D
from statsmodels.stats.proportion import proportion_confint

ink="#142e46"
colors=["#006e78","#b04914"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,"axes.labelcolor":ink,
 "axes.titlecolor":ink,"axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#bac7d3",
 "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold","axes.titlepad":9,"axes.titlesize":11})
def header(fig,title,names):
    fig.text(.055,.955,title,fontsize=17,va="top",weight="bold")
    fig.legend([Line2D([],[],lw=2.4,color=c,ls=ls) for c,ls in zip(colors,["-","--"])],
               names,frameon=False,loc="upper left",bbox_to_anchor=(.045,.906),ncol=3)
def style(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#e3ebf1",lw=.75)
    ax.set_ylim(-.01,1.015)
    ax.yaxis.set_major_locator(MultipleLocator(.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.tick_params(length=0,pad=5,labelsize=9)
def draw(ax,data,title,policy=False):
    style(ax)
    ax.set_xlim(-.012,1.012)
    ax.xaxis.set_major_locator(MultipleLocator(.25))
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    row=data.iloc[0]
    ax.set_title(f"{title}   ·   {row.N:,} parents, {row.Ibc} Ibc",loc="left")
    ax.axhline(row.Ibc/row.N,color="#6a798b",ls=":",lw=1.2)
    for arm,c,ls in zip(C["arms"],colors,["-","--"]):
        s=data[data.arm.eq(arm)].dropna(subset=["precision"])
        ax.step(np.r_[0,s.recall],np.r_[s.precision.iloc[0],s.precision],where="pre",color=c,ls=ls,lw=1.7)
        if policy:
            sel=s[s.K.isin(C["caps"])]
            ax.scatter(sel.recall,sel.precision,s=34,color=c,edgecolor="white",lw=.7,zorder=4)
def saveplot(fig,path):
    fig.savefig(path,dpi=145,facecolor="white")
    plt.close(fig)
def execute(out):
    cap=OUT/"capacity"
    r=read(cap,"pr_curves")
    path=read(cap,"seasonal_path")
    legend=["Augmented Villar–LightGBM","Unaugmented Villar–LightGBM"]
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(left=.092,right=.97,top=.80,bottom=.15,hspace=.46,wspace=.23)
    header(fig,"Finding Ibc supernovae across four seasons   /   2020–23",legend)
    for j,pop in enumerate(("matched","full")):
        label="Matched" if j==0 else "Full"
        draw(axs[0,j],r[r.population.eq(pop)&r.fold.eq("pooled")],label+" · pooled scores")
        draw(axs[1,j],path[path.population.eq(pop)],label+" · seasonal caps",True)
        axs[1,j].set_xlabel("Recall")
        axs[j,0].set_ylabel("Precision")
    fig.text(.055,.042,"Dots mark 5, 10 and 20 reviews per season. Dotted lines show prevalence. Only complete score groups can be selected.\n"
             "The upper row applies one cutoff across seasons. The lower row applies the same capacity to each season. Pointwise 95% intervals are in the tables.",fontsize=9)
    saveplot(fig,out/"precision_recall.png")
    fig,axs=plt.subplots(3,3,figsize=(15,10))
    fig.subplots_adjust(left=.074,right=.974,top=.826,bottom=.115,hspace=.54,wspace=.235)
    header(fig,"Precision and recall by validation fold",legend)
    for i,(pop,year) in enumerate([(pop,str(y)) for pop in ("matched","full") for y in C["years"]]+[("diagnostic","2019")]):
        ax=axs.ravel()[i]
        draw(ax,r[r.population.eq(pop)&r.fold.eq(year)],pop.capitalize()+" "+year)
        if i==8:ax.set_facecolor("#f3f6f8")
        if i%3==0:ax.set_ylabel("Precision")
        if i>=6:ax.set_xlabel("Recall")
    fig.text(.055,.028,"Dotted lines show fold prevalence. The shaded 2019 panel is diagnostic only. It contributes to no decision or cap. The table gives every observed level and its pointwise 95% intervals.",fontsize=9)
    saveplot(fig,out/"seasons.png")
    curves=read(OUT/"power","power_steps")
    table=read(OUT/"power","power")
    fig,ax=plt.subplots(figsize=(11,6.5))
    fig.subplots_adjust(left=.106,right=.951,top=.79,bottom=.225)
    header(fig,"How large a gain would usually be detected?",["Matched design  ·  397 parents, 51 Ibc","Count-only design  ·  956 parents, 37 Ibc"])
    style(ax)
    ax.set_xlim(0,.20)
    ax.set_xlabel("Population gain in average precision",labelpad=8)
    ax.set_ylabel("Probability of detection",labelpad=8)
    ax.axhline(.8,ls=":",color=ink)
    ax.text(.198,.77,"80% target",ha="right",va="top")
    for j,(lbl,c,ls) in enumerate(zip(P["populations"],colors,["-","--"])):
        t=curves[curves.design.eq(lbl)]
        k=t.detected.to_numpy()
        lo,hi=proportion_confint(k,P["simulations"],method="wilson")
        x=t.gain.to_numpy()
        ax.fill_between(x,lo,hi,step="post",color=c,alpha=.13,lw=0)
        ax.step(x,k/P["simulations"],where="post",color=c,ls=ls,lw=2.0)
        m=table[table.design.eq(lbl)&table.method.eq("score_displacement")].iloc[0].mde
        y=k[np.flatnonzero(x==m)[0]]/P["simulations"]
        ax.plot(m,y,"o",color=c,mec="white",ms=8)
        ax.annotate(f"+{m:.4f}",(m,y),xytext=((-40,15) if j else (12,-23)),textcoords="offset points",color=c,weight="bold")
    for x,label,yy in [(.0149,"Matched gain  +0.0149",.64),(.0575,"Full gain  +0.0575",.95)]:
        ax.axvline(x,color="#708492",lw=1,ls=":")
        ax.text(x+.002,yy,label,va="center",fontsize=9)
    fig.text(.054,.046,"Each design uses paired development scores, 1,000 synthetic cohorts and 2,000 paired parent draws per cohort.\n"
             "Shading gives pointwise 95% Monte Carlo intervals. Dots mark the first attainable gain with at least 80% detection.\n"
             "Simulated positive scores move together. These are pooled planning scenarios. No final-window scores were used.",fontsize=9.5)
    saveplot(fig,out/"power.png")
if __name__=="__main__":
    with run("figures") as out:execute(out)
