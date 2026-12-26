"""Regenerate vector figures from the released tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
OUT=ROOT/'paper'
BLUE='#006998'
RED='#bb5100'
INK='#1a2f3b'
GRID='#d5e0e4'
plt.rcParams.update({'font.size':8.5,'font.family':'DejaVu Sans','pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':GRID,
    'axes.labelcolor':INK,'axes.titlecolor':INK,'axes.titleweight':'bold','text.color':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.axisbelow':True,'axes.titlesize':9.5,
    'xtick.major.size':2,'ytick.major.size':2,'legend.frameon':False})
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':datetime(2026,12,20,tzinfo=timezone.utc)})
    plt.close(fig)
def forest():
    d=pd.read_csv(R/'intervals.csv').query("arm=='gain' and metric=='Brier'")
    s=pd.read_csv(R/'label_sensitivity.csv')
    months=pd.read_csv(R/'month_clusters.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.02,2.26),sharey=True)
    fig.subplots_adjust(left=.227,bottom=.225,top=.84,right=.984,wspace=.21)
    labels=['All objects','Failed fit','Fewer than 14 visits','No prior flag','Spectrum link','Conflicts removed','Month clusters']
    for ax,panel in zip(axes,['ATLAS','ZTF']):
        g=d[d.panel==panel].set_index('group')
        z=s[s.panel==panel].set_index('group')
        rows=[g.loc[k] for k in ('all','failed','sparse','unexposed')]+[z.loc[k] for k in ('inventory_match','conflicts_removed')]+[months[months.panel==panel].iloc[0]]
        ax.axvline(0,color=INK,lw=.8,zorder=1)
        ax.axhspan(5.52,6.48,color='#e6f2f6',ec='none',zorder=0)
        ax.set_yticks(range(7),labels[::-1])
        ax.tick_params(axis='y',length=0,pad=6)
        for j,row in enumerate(rows):
            x,lo,hi=1000*np.array([row.value,row.lo,row.hi])
            tone=BLUE if j<4 else RED
            ax.errorbar(x,6-j,xerr=[[x-lo],[hi-x]],fmt='o' if j<4 else 's',ms=4.3,
                        color=tone,lw=1.25,capsize=2.3,capthick=1)
        ax.set_title(panel,loc='left',pad=6)
        ax.set_ylim(-.5,6.5)
        ax.set_xlim(*((-8.5,10) if panel=='ATLAS' else (-1.6,6.2)))
        ax.set_xticks([-8,-4,0,4,8] if panel=='ATLAS' else [-1,0,1,2,3,4,5,6])
        ax.grid(axis='x',color=GRID,lw=.5)
        ax.spines['left'].set_visible(False)
    fig.text(.61,.028,'Brier reduction relative to fitted curves  (× 1,000)',ha='center')
    save(fig,'effects')

def reliability():
    d=pd.read_csv(R/'calibration.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.02,2.68),sharey=True)
    fig.subplots_adjust(left=.104,bottom=.19,top=.81,right=.991,wspace=.1)
    for ax,panel in zip(axes,['ATLAS','ZTF']):
        ax.plot([0,.7],[0,.7],ls='--',color='#64818e',lw=.95)
        for arm,marker,color,label in [('Villar','s',RED,'Fitted curves'),('OANet','o',BLUE,'OANet')]:
            x=d[(d.panel==panel)&(d.arm==arm)]
            ax.errorbar(x.predicted,x.observed,yerr=[np.maximum(x.observed-x.lo,0),np.maximum(x.hi-x.observed,0)],
              color=color,fmt=marker,markersize=4.6,lw=1.1,capsize=2.2,markeredgecolor='white',
              markeredgewidth=.55,label=label)
        ax.set_xlim(-.017,.45)
        ax.set_ylim(-.02,.715)
        ax.set_xticks([0,.1,.2,.3,.4])
        ax.set_yticks([0,.2,.4,.6])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_title(panel,loc='left',pad=6)
        ax.grid(color=GRID,lw=.45)
    axes[0].set_ylabel('Observed Ibc fraction')
    fig.text(.55,.018,'Mean predicted Ibc probability',ha='center')
    axes[1].legend(loc='lower right',bbox_to_anchor=(.985,1.0),ncols=2,borderaxespad=0,handletextpad=.15,columnspacing=1,fontsize=8)
    save(fig,'reliability')

def transfer():
    d=pd.read_csv(R/'adapted.csv').set_index('arm')
    m=pd.read_csv(R/'metrics.csv').query("panel=='ZTF' and group=='all'").set_index('arm')
    fig,ax=plt.subplots(figsize=(3.39,1.95))
    fig.subplots_adjust(left=.31,bottom=.25,right=.97,top=.82)
    for i,(k,a,c,mark,title) in enumerate([('Villar_units','Villar',RED,'s','Fitted curves'),('OANet','OANet',BLUE,'o','OANet')]):
        values=[d.loc[k+'_raw','Brier'],d.loc[k,'Brier'],m.loc[a,'Brier']]
        ax.scatter(values,np.array([2,1,0])+(.115 if i==0 else -.115),color=c,s=20,marker=mark,label=title,zorder=3)
    ax.axvline(d.loc['local_prior','Brier'],color=INK,ls='--',lw=.8)
    ax.set_yticks([2,1,0],['Transferred','Recalibrated','Local fit'])
    ax.set_ylim(-.5,2.5)
    ax.set_xlim(.028,.082)
    ax.set_xticks([.03,.04,.05,.06,.07,.08])
    ax.grid(axis='x',color=GRID,lw=.5)
    ax.set_xlabel('Later ZTF Brier score')
    ax.legend(loc='lower center',bbox_to_anchor=(.38,1.0),ncols=2,handletextpad=.2,columnspacing=1,borderaxespad=.1,fontsize=8)
    save(fig,'transfer')
if __name__=='__main__':
    forest()
    reliability()
    transfer()
