"""One-column IEEE figure. Marginal exploratory post hoc intervals only."""
from pathlib import Path
import os
root=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(root/'.tmp'/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
f=pd.read_csv(root/'tables/taxonomy.csv')
a=f[(f.cohort=='Pooled')&(f.model=='missed_by_all')&(f.denominator=='Ibc in group')].set_index(['dimension','group'])
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans','axes.unicode_minus':False})
fig=plt.figure(figsize=(3.48,3.05))
ax=fig.add_axes([.318,.16,.471,.825])
s=[('bands','1','One band'),('bands','2','Two bands'),None,('count_bin','1–6','1–6 obs.'),('count_bin','7–13','7–13 obs.'),('count_bin','14–24','14–24 obs.'),('count_bin','25+','≥25 obs.'),None,('label','SN Ib','Ib'),('label','SN Ib/c','Ib/c'),('label','SN Ic','Ic'),('label','SN Ic-BL','Ic-BL')]
ax.set_ylim(-.55,10.85)
ax.set_xlim(-2,102)
ax.set_yticks([]);ax.set_xticks([0,25,50,75,100])
ax.tick_params(length=0,pad=3)
for sp in ax.spines.values():sp.set_visible(False)
ax.set_axisbelow(True)
ax.xaxis.grid(color='#d2d9df',lw=.5)
ax.set_xlabel('Missed by all three (%)',labelpad=2)
ax.text(-69,10.45,'Group',weight='bold',va='center',ha='left')
ax.text(143,10.45,'Misses',weight='bold',va='center',ha='right')
y=9.4
for i,line in enumerate(s):
    if line is None:
        ax.plot([-69,143],[y+.32,y+.32],color='#bcc7d0',lw=.5,clip_on=False)
        y-=.4
        continue
    col='#124f69' if i<7 else '#8b422c'
    dim,g,title=line
    r=a.loc[dim,g]
    ax.text(-69,y,title,ha='left',va='center')
    ax.plot([100*r.lo,100*r.hi],[y,y],lw=1.3,color=col,marker='|',ms=4.5,markeredgewidth=.85)
    ax.plot(100*r.rate,y,'o' if i<7 else 's',color=col,ms=4)
    ax.text(143,y,f'{int(r.x)}/{int(r.n)}',ha='right',va='center')
    y-=.94
fig.savefig(root/'paper/shared_misses.pdf',metadata={'CreationDate':None,'Title':'Exploratory post hoc shared Ibc misses','Creator':'OANet'})
