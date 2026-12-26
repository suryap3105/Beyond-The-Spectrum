"""Draw the workflow and two charts from archived aggregates. No model or parent data are read."""
from pathlib import Path
import os
here=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(here/'.tmp'/'matplotlib')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,'axes.unicode_minus':False})
navy='#153c55';teal='#086b65';rust='#9e4625';muted='#526371';gray='#ced7db'
def write(f,name):
    f.savefig(here/'figures'/(name+'.pdf'),metadata={'Title':name,'CreationDate':None})
    plt.close(f)
# Architecture and provenance summarized from the frozen decision specifications.
f=plt.figure(figsize=(7.10,2.03))
a=f.add_axes([0,0,1,1]);a.set_xlim(0,7.1);a.set_ylim(0,2.03);a.axis('off')
def panel(x,y,w,h,title,body,c=navy):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.007,rounding_size=0.035',fc='#f8fafb',ec=c,lw=.83))
    a.text(x+w/2,y+h-.115,title,ha='center',va='center',color=c,fontsize=8.3,weight='bold')
    a.text(x+w/2,y+(h-.21)*.49,body,ha='center',va='center',color='#17272f',fontsize=7.85,linespacing=1.23)
def arrow(x1,y1,x2,y2):
    a.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color=muted,lw=.95,shrinkA=1,shrinkB=1,mutation_scale=8))
panel(.035,.67,1.22,.82,'Survey prefix','First detection\nto day 90\nTimes, bands,\nfluxes and errors')
panel(1.50,1.25,1.63,.69,'Physical fits','SALT2, diffusion,\nplateau and cooling\n94 descriptors',teal)
panel(1.50,.22,1.63,.69,'TimeModAttn','Two masked streams\nIrregular times\nNo fit required')
panel(3.44,.22,1.52,.69,'Admission','Either path passes\nits frozen threshold\nKeep fit status')
panel(3.44,1.25,1.52,.69,'Host data for C2','Coordinate match\nDistance, colour,\nluminosity and offset',rust)
panel(5.31,.22,1.74,.69,'Review list','Rank eligible scores\nWhole boundary ties\nNo automatic label')
panel(5.31,1.25,1.74,.69,'Physical ranker','P0′ or C1 uses fits\nC2 also uses hosts\nNo temporal weight',teal)
arrow(1.255,1.12,1.5,1.59);arrow(1.255,1.01,1.5,.56);arrow(3.13,.56,3.44,.56)
arrow(2.91,1.25,3.62,.91);arrow(4.96,.56,5.31,.56);arrow(6.18,1.25,6.18,.91)
arrow(4.96,1.59,5.31,1.59)
a.plot([3.13,3.25,3.25,5.13,5.13],[1.71,1.71,2,2,1.78],color=muted,lw=.9)
arrow(5.13,1.80,5.31,1.80)
a.text(.035,.055,'The original combined risk-control model used a different score. This diagram shows the later fixed-capacity design.',fontsize=7.65,color=muted,va='center')
write(f,'architecture')
# Capacity series, host_dev/confirmation/results/queues.csv, scope=pooled.
f=plt.figure(figsize=(3.48,2.6));a=f.add_axes([.128,.19,.82,.63])
for v,c,m,l in [([14,29,46],teal,'o','P0′'),([13,29,41],navy,'s','Pretrained'),([10,25,39],rust,'^','Nested'),([6,15,32],muted,'D','SVI')]:
    a.plot([25,62,125],v,marker=m,color=c,label=l,mfc='white' if l=='P0′' else c,ms=6 if l=='P0′' else 3.7,lw=1.35,ls='--' if l=='Pretrained' else ':' if l=='SVI' else '-')
a.set(xlim=(18,131),ylim=(0,50),yticks=[0,10,20,30,40,50],xticks=[25,62,125],xlabel='Total reviews in three trigger periods',ylabel='Ibc selected')
a.set_axisbelow(True);a.grid(axis='y',lw=.45,color=gray);a.tick_params(length=0,pad=3)
for v in ['top','right']:a.spines[v].set_visible(False)
for v in ['bottom','left']:a.spines[v].set_color(gray)
a.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,borderpad=0,fontsize=7.8)
a.annotate('29 each',xy=(62,29),xytext=(30,40),color=navy,arrowprops={'arrowstyle':'->','lw':.7,'color':navy})
write(f,'capacity')
# Paired estimates from host_dev/GATE_H2.md, confirmation/README.md,
# host_exploration/README.md, g7_round/GATE_S.md and the frozen audit.
rows=[
('Development · 75 reviews',None),('P0′ − matched SVI',16,4,26),('H1 − P0′',1,-4,6),('H2 − P0′',0,-5,6),
('Confirmation · 62 places',None),('P0′ − nested',4,-4,12),('H3 − P0′',-3,-10,5),('H1 − P0′ (late)',0,-3,5),('H2 − P0′ (late)',3,-2,7),
('Rolling development · 146 reviews',None),('C2 − C1',5,-3,12),('G7 · 29 reviews',None),('C2 − P0′',-1,-4,4),('C2 − pretrained',6,1,11)]
f=plt.figure(figsize=(3.47,3.19));a=f.add_axes([.365,.15,.385,.835]);a.set(xlim=(-12,28),ylim=(-.65,len(rows)-.42))
a.set_yticks([]);a.set_xticks([-10,0,10,20]);a.tick_params(length=0,pad=2);a.set_xlabel('Difference in Ibc count',labelpad=2)
for s in a.spines.values():s.set_visible(False)
a.axvline(0,color='#849298',ls='--',lw=.85,zorder=0)
for j,t in enumerate(rows):
    y=len(rows)-j-1
    if t[1] is None:
        a.axhspan(y-.44,y+.44,xmin=-1,xmax=1.635,fc='#e9eff2',ec='none',clip_on=False)
        a.text(-49,y,t[0],va='center',ha='left',fontsize=7.7,color=navy,weight='bold')
    else:
        l,m,x,z=t
        c=teal if j==5 else navy
        a.plot([x,z],[y,y],lw=1.1,color=c,marker='|',ms=4);a.plot(m,y,'s' if j==5 else 'o',ms=4.1,color=c)
        a.text(-49,y,l,va='center',ha='left',fontsize=7.3)
        a.text(52.6,y,f'{m} [{x}, {z}]'.replace('-','−'),ha='right',va='center',fontsize=7.4)
write(f,'paired')
