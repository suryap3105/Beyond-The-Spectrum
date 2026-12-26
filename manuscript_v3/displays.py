"""Typeset reported aggregates. No inference on individual objects."""
from pathlib import Path
import csv,math,json,os
os.environ['MPLCONFIGDIR']=str(Path('.tmp').absolute())
from collections import defaultdict
N={'P0':'PR','P0prime':'PR','SP':'Superphot+ (VI)','nested':'Superphot+ (NS)','published':'Superphot+ (released)','SPcuts':'Superphot+ (quality-cut)','H3':'Rank average','combined':'Physical + temporal','H1':'PR+distance','H2':'PR+environment','C1':'PR-expanded','C2':'PR+host','P1':'Class-weighted','P2':'Learning-to-rank'}
order='P0 nested published SP SPcuts combined H3 H1 H2'.split()
colors=dict(zip(order+['C1','C2','P1','P2'],['#123352','#bd4a15','#742c8c','#137c84','#866504','#575961','#9d4678','#006550','#2d63ad','#485b8a','#037666','#287593','#ae583e']))
colors['P0prime']=colors['P0']
c='results_queues';h='metrics';u='g7_round_release_outcomes_summary';t='taxonomy'
data={}
def rows(f,**conditions):
 if f not in data:
  data[f]=[dict(r,_file=f+'.csv',_line=i) for i,r in enumerate(csv.DictReader(open('evidence/'+f+'.csv',encoding='utf-8-sig')),2)]
 return [r for r in data[f] if all(r[k]==str(v)for k,v in conditions.items())]
def one(f,**conditions):
 rr=rows(f,**conditions)
 assert len(rr)==1,(f,conditions)
 return rr[0]
def val(r,k,d=1,s=100):
 v=r[k]
 if v=='':return '--'
 return f'{float(v)*s:.{d}f}'
def ci(r,k,d=1,s=100):
 if r[k]=='':return '---'
 return val(r,k,d,s)+' ['+val(r,k+'_lo',d,s)+', '+val(r,k+'_hi',d,s)+']'
def write(f,s):Path(f+'.tex').write_text(s.strip()+'\n',encoding='utf8')
def qrow(r,name):
 return ' & '.join([name,r['tp']+'/'+r['reviews'],r['fp'],ci(r,'precision'),ci(r,'recall'),ci(r,'enrichment',2,1)])+r'\\'
def primary(a,k=25):return one(h if a in ['H1','H2'] else c,arm=a,k=k,scope='pooled')
def withrow(a):return one(u,arm=a,scope='pooled')
def tables():
 for k,cap,label,rs,note in [
 ('confirmation','Chronological confirmation at the registered seasonal capacity','confirm',[(N[a],primary(a))for a in order]+[(year if year!='2026' else 'Jan.--June 2026',one(c,arm='P0',scope=year,k=25))for year in ['2024','2025','2026']],r'Pooled queues cover 109 Ibc among 2,029 parents. The last three rows show PR alone with 29, 62 and 18 eligible Ibc respectively. The rank average omitted a boundary tie. Distance and environment results are exploratory. Capacity-bounded maximum recall is 56.9\% (62/109).'),
 ('withheld','Withheld objects at a single pooled capacity','withheld',[(N[a],withrow(a)) for a in ('C2','P0prime','published')],r'The single budget covered 37 Ibc among 956 parents. Capacity-bounded maximum recall is 78.4\% (29/37). Only PR+host had a primary claim. The reference and released-fold comparisons are descriptive.')]:
  ss=[r'\begin{table*}[t]',r'\caption{'+cap+'}',r'\label{tab:'+label+'}',r'\centering\small',r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule',r'Ranker or period & Ibc / reviewed & Controls & Precision (\%) & Recall (\%) & Enrichment ($\times$)\\\midrule']
  for i,(name,r) in enumerate(rs):
   if i in (7,9):ss.append(r'\midrule')
   ss.append(qrow(r,name))
  ss.extend([r'\bottomrule\end{tabular*}',r'\noteunder{'+note+r' Brackets give 95\% intervals.}',r'\end{table*}'])
  write(k,'\n'.join(ss))
 s=[r'\begin{table*}[t]',r'\caption{Exploratory Ibc recall by registry exposure and limits from incomplete identification}',r'\label{tab:reg}',r'\centering\small',r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule',r'Set & Ranker & Registry only & Other covered & Unknown & Registry-only bounds (\%)\\\midrule']
 for j,A in [('Confirmation',['P0','published','nested']),('G7',['C2','P0','published'])]:
  if j=='G7':s.append(r'\midrule')
  for a in A:
   w=['Confirmation' if j=='Confirmation' else 'Withheld',N[a]]
   for x in ['registry_only','other_covered','unknown']:
    r=one('registry_recall',model=a,cohort=j,exposure=x)
    w.append(r['x']+'/'+r['n']+' ['+val(r,'lo',0)+', '+val(r,'hi',0)+']' if int(r['n']) else '---')
   if j=='Confirmation':
    b=one('registry_bounds',model=a,cohort=j,exposure='registry_only');w.append('['+val(b,'minimum')+', '+val(b,'maximum')+']')
   else:w.append('Complete')
   s.append(' & '.join(w)+r'\\')
 s.extend([r'\bottomrule\end{tabular*}',r'\noteunder{Cells give selected/eligible Ibc and 95\% Wilson limits in percent. The last column gives identification bounds from unknown exposure, without a sampling adjustment. A dash denotes an empty group.}',r'\end{table*}'])
 write('registry','\n'.join(s))
def figdata():
 d=[]
 def reg(f,r,label,cols,extra=''):
  for col in cols.split():d.append([f,label,r['_file'],r['_line'],col,r[col],extra])
 for a in order:
  for k in (10,25,50):reg('capacity',primary(a,k),a,'k reviews tp','pooled budgets in CONFIG.json')
 for dim,groups in [('count_bin',['1–6','7–13','14–24','25+']),('density',['sparse','non-sparse']),('bands',['1','2']),('label',['SN Ib','SN Ib/c','SN Ic','SN Ic-BL'])]:
  for g in groups:reg('misses',one(t,model='missed_by_all',dimension=dim,cohort='Pooled',group=g,denominator='Ibc in group'),g,'x n rate lo hi',dim)
 for a in ('P1','P2'):reg('paired',one('paired_differences',season='pooled',arm=a,K=25),a,'per_season per_season_lo per_season_hi','per season vs PR')
 for a in ('SP','H1','H2','H3'):reg('paired',one('dev',scope='all',k=25,metric='tp',arm=a+'-P0'),a,'value low high','development vs PR')
 reg('paired',one('g7_round_development_paired',scope='pooled',metric='tp',arm='C2-C1'),'C2','point lo hi','rolling vs PR-expanded')
 for a in order[1:]:
  r=one('paired' if a in ('H1','H2') else 'results_paired',arm=a,ref='P0',scope='pooled',k=25)
  reg('paired',r,a,'tp tp_lo tp_hi','chronological vs PR')
 for a in ['P0prime','published']:reg('paired',one('g7_round_release_outcomes_paired',arm='C2-'+a,metric='tp'),'C2','point lo hi','withheld vs '+a)
 return d
def figures():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import FancyBboxPatch
 import numpy as np
 plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'text.color':'#142d43','xtick.color':'#2b4154','ytick.color':'#2b4154'})
 def save(f):
  plt.savefig('figures/'+f+'.pdf',bbox_inches='tight',pad_inches=.045,metadata={'CreationDate':None,'ModDate':None});plt.close()
 fig,ax=plt.subplots(figsize=(3.46,2.15));ax.axis('off')
 for i,(head,body) in enumerate([('Admission','Physical or temporal screen'),('Physical fits','Four competing models'),('Ranker','Scores on supported fits'),('Review list','Top scores within budget')]):
  y=1-i*.27
  ax.add_patch(FancyBboxPatch((.01,y-.095),.98,.19,boxstyle="round,pad=.006,rounding_size=.018",facecolor='#e9f2f5' if i!=3 else '#123352',edgecolor='none'))
  for x,txt,weight in [(.032,head,'bold'),(.37,body,'normal')]:ax.text(x,y,txt,ha='left',va='center',fontsize=8.25,fontweight=weight,color='white' if i==3 else '#123352')
  if i:ax.annotate('',(.5,y+.09),(.5,y+.18),arrowprops={'arrowstyle':'-|>','lw':1,'color':'#037666','shrinkA':0,'shrinkB':0})
 ax.set_ylim(.07,1.12);save('workflow')
 fig,ax=plt.subplots(figsize=(7.2,2.56));ax.set_xlim(-33,78);ax.set_ylim(8.6,-1.1);ax.axis('off')
 for j,txt in enumerate(['25 reviews','62 reviews','125 reviews']):ax.text(j*27,-.75,txt,fontweight='bold',fontsize=9)
 for i,a in enumerate(order):
  co=colors[a];ax.text(-32,i,N[a],color=co,va='center',fontweight='bold' if a=='P0' else 'normal')
  if i==7:ax.axhline(6.5,color='#97a6af',lw=.5,ls='--')
  for j,k in enumerate((10,25,50)):
   r=primary(a,k);x=j*27;v=int(r['tp']);ax.plot([x,x+20],[i,i],color='#e5ebef',lw=2);ax.plot([x,x+v*.4],[i,i],color=co,lw=2.4);ax.scatter([x+v*.4],[i],s=14,color=co);ax.text(x+23,i,str(v),ha='right',va='center',fontsize=8.8)
 save('capacity')
 rr=figdata()
 def group(f):
  by=defaultdict(list)
  for key,g,fn,ln,k,v,e in rr:
   if key==f:by[g,e].append(float(v))
  return by
 fig,ax=plt.subplots(figsize=(7.1,5.05));ax.set_xlim(-68,31);ax.set_ylim(22,-1);ax.axis('off')
 for y,txt in [(0,'Development  /  difference per season vs PR'),(3,'Development  /  total difference vs PR'),(8,'Rolling development  /  total difference vs PR-expanded'),(10,'Chronological confirmation  /  total difference vs PR'),(19,'Withheld objects  /  total difference')]:
  ax.axhspan(y-.46,y+.46,color='#eaf1f4');ax.text(-67,y,txt,fontweight='bold',va='center',fontsize=8.8)
 for y,(k,v) in zip([1,2,4,5,6,7,9,*range(11,19),20,21],group('paired').items()):
  a,e=k; x,l,r=v; col=colors[a];txt=N[a]+(' minus '+N[e.split()[-1]] if y>=20 else '')
  if y>=11 and a in ['H1','H2']:txt+=' (exploratory)'
  ax.text(-67,y,txt,va='center',fontsize=8.4);ax.plot([0,0],[y-.5,y+.5],lw=.8,color='#83939f');ax.plot([l,r],[y,y],lw=1.5,color=col);ax.scatter(x,y,color=col,s=30,marker='s' if a=='nested' else 'o',zorder=3)
  ax.text(30,y,(f'{x:.2f}  [{l:.2f}, {r:.2f}]' if y<3 else f'{x:g}  [{l:g}, {r:g}]').replace('-','−'),ha='right',va='center',fontsize=8.4)
 save('paired')
 fig,ax=plt.subplots(figsize=(3.48,2.85));ax.set_xlim(-.62,1.42);ax.set_ylim(11.6,-.6);ax.set_yticks([]);ax.grid(axis='x',lw=.55,color='#d2dae1');ax.set_axisbelow(True);ax.set_xticks([0,.5,1],['0','0.5','1']);ax.tick_params(axis='x',labelsize=8)
 for i,((k,e),(x,n,p,l,r)) in enumerate(group('misses').items()):
  txt=(k+' visits' if e=='count_bin' else k+' band'+('s'if k=='2'else '')if e=='bands' else k.replace('SN ','').capitalize()if e=='density' else k)
  ax.text(-.60,i,txt,va='center',fontsize=8.0);ax.plot([l,r],[i,i],lw=1.45,color='#356177');ax.scatter(p,i,s=22,color='#133650',zorder=3);ax.text(1.42,i,f'{int(x)}/{int(n)}',va='center',ha='right',fontsize=8)
  if i in [3,5,7]:ax.axhline(i+.5,color='#cbd6de',lw=.6)
 save('misses')
 with open('figures/data.csv','w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow('figure group evidence row column value context'.split());w.writerows(rr)
if __name__=='__main__':tables();figures()
