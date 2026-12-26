from base5 import *
from passbands4 import template,curves,filters,L
from scipy.special import softmax
def replay(stats):
 z=table(O/'yse.csv')
 d=pd.read_csv(O/'yse_phot.csv.gz')
 info=pd.read_csv(L/'templates.csv');bank=[];families=[]
 # Shape only. Profile a non-negative amplitude and time of peak at each template.
 shifts=np.arange(-15,36,3);grid=np.arange(-40,111.)
 for r in info.itertuples():
  t,w,sed,_,_=template(r.name)
  for red in [.025,.075]:
   a=np.array([sed@b[0] for b in filters(w,curves(),np.array([red]),np.array([.15]))])
   t0=t[a[1].argmax()]
   bank.append(np.array([np.interp(grid,(t-t0)*(1+red),u,left=0,right=u[-1]) for u in a])/a.max())
   families.append(r.family if r.family in ['Ia','II'] else 'Ibc')
 bank=np.array(bank);families=np.array(families)
 out=[]
 for o,v in d.groupby('parent'):
  v=v[(v.mjd>=z.at[o,'trigger'])&(v.mjd<=z.at[o,'trigger']+90)].drop_duplicates()
  if not all((v.band==k).sum()>=2 for k in 'XYi'):continue
  for band in ['X','Y','XY','XYi']:
   u=v[v.band.isin(list(band))]
   t=np.rint(u.mjd.values-z.at[o,'trigger']).astype(int);b=np.array(['XYi'.index(k) for k in u.band])
   y=u.flux.values
   e=np.hypot(u.sigma.values,.10*np.abs(y))
   x=bank[:,b,(t-shifts[:,None]+40).clip(0,len(grid)-1)].reshape(-1,len(t))
   x=x/e;y=y/e
   loss=(y@y-(x@y).clip(0)**2/np.maximum((x*x).sum(1),1e-25)).reshape(len(bank),-1).min(1)/max(1,len(t))
   # One best template per family. No YSE labels in the score.
   logits=np.array([-loss[families==k].min()/2 for k in ['Ia','II','Ibc']])
   p=softmax(logits)
   out.append(dict(parent=o,bands=band,CC=logits[1:].max()-logits[0],envelope=logits[2]-logits[1],Ibc=p[2]))
 f=pd.DataFrame(out);write(f,'yse_template_scores.csv')
 f['truth']=f.parent.map(z.truth);rows=[]
 for b,q in f.groupby('bands'):
  for task in ['CC','envelope','Ibc']:
   u=q[q.truth!='Ia'] if task=='envelope' else q
   rows.append(dict(panel='YSE fixed template',task=task,bands=b,**stats(u.truth!='Ia' if task=='CC' else u.truth=='Ibc',u[task])))
 print([(r['bands'],r['n'],r.get('AUC')) for r in rows if r['task']=='envelope'])
 return rows
