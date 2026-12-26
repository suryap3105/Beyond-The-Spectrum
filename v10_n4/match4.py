"""Match within held-out rotation using no prediction scores. Report conditional contrasts."""
from lib4 import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
def match(q):
 # Fixed distance calipers in log count, observer span, z, MW E(B-V), peak support and phase location.
 s=q.copy()
 s['count']=np.log1p(s.n)
 s['when']=s.peak_day/s.span.clip(lower=1)
 keys=['count','span','z','ebv','inside','when']
 s=s.dropna(subset=keys)
 s=s[s.z.between(.001,.35)]
 a=s[s.truth.eq('Ibc')];b=s[~s.truth.eq('Ibc')]
 if not len(a) or not len(b):return []
 scale=np.array([.9,25,.04,.06,.5,.5])
 d=cdist(a[keys].values/scale,b[keys].values/scale)
 i,j=linear_sum_assignment(np.where(d<=1.65,d,1e5))
 return [(a.index[l],b.index[r],d[l,r]) for l,r in zip(i,j) if d[l,r]<=1.65]
def analyses(frames,split='dev'):
 outputs=[];pairrows=[];discrimination=[];descriptive=[]
 for panel,t,models in frames:
  for family,g in t.groupby('branch'):
   for k in ['rest_mid','rest_post','rest_dv','obs_dv','flatten','asymmetry']:
    x=g[k].dropna()
    descriptive.append(dict(panel=panel,branch=family,measurement=k,n=len(x),total=len(g),median=x.median() if len(x) else None))
  for key,model in models.items():
   for axis,y,select,col in [('mechanism',t.truth.ne('Ia'),t.truth.notna(),'CC'),('envelope',t.truth.eq('Ibc'),t.truth.ne('Ia'),'envelope'),('Ibc_Ia',t.truth.eq('Ibc'),t.truth.ne('II'),'Ibc_Ia')]:
    ix=t.index[select&model.usable]
    p=model[col].loc[ix]
    if y.loc[ix].nunique()==2:discrimination.append(dict(panel=panel,model=key,axis=axis,n=len(ix),auc=roc_auc_score(y.loc[ix],p)))
  groups={'Ia':t.truth.eq('Ia'),'II':t.truth.eq('II'),'peculiar':t.branch.isin(['91bg','Iax','00cx'])}
  for b in ['normal','Ia_unspecified','91bg','Iax','00cx','IIb','IIP','IIP_L','IIn']:groups[b]=t.branch.eq(b)
  for name,mask in groups.items():
   for positive in (['Ibc','Ib','Ic','Ic_BL'] if name in ('Ia','II','peculiar') else ['Ibc']):
    pos=t.truth.eq('Ibc') if positive=='Ibc' else t.branch.eq(positive)
    for support in (['all','dv'] if name in ('Ia','II','peculiar') and positive=='Ibc' else ['all']):
     subset=t[(mask|pos)&models['plain'].usable]
     if support=='dv':subset=subset[subset.rest_dv.notna()]
     ix=sum([match(g) for _,g in subset.groupby('fold')],[])
     row=dict(panel=panel,negative=name,positive=positive,support=support,n=len(ix))
     if ix:
      ip,ic,d=zip(*ix);row['distance']=np.median(d)
      col='envelope' if t.loc[ic[0],'truth']=='II' else 'Ibc_Ia'
      margins={}
      for key,m in models.items():
       p=logit(m[col].clip(.0000001,.9999999))
       margins[key]=p.loc[list(ip)].values-p.loc[list(ic)].values
       row[key+'_wins']=sum(margins[key]>0);row[key+'_gap']=np.median(margins[key])
      gain=margins['rest']-margins['plain']
      row['median_gain']=np.median(gain)
      wins=sum(gain>1e-10);losses=sum(gain< -1e-10)
      row['improved']=wins;row['worsened']=losses
      row['sign_p']=binomtest(wins,wins+losses).pvalue if wins+losses else 1
      row['K_gain']=np.median(margins['rest']-margins['obs'])
      for i,(x,y,cost) in enumerate(ix):
       pairrows.append(dict(panel=panel,negative=name,positive=positive,support=support,case=x,control=y,distance=cost,**{k:v[i] for k,v in margins.items()}))
     outputs.append(row)
 for tag,records in [('matched',outputs),('pairs',pairrows),('axis_auc',discrimination),('physical',descriptive)]:
  save(pd.DataFrame(records),split+'_'+tag+'.csv')
 q=pd.DataFrame(outputs)
 if 'rest_wins' in q:print(q.query("negative in ['Ia','II','peculiar'] and positive=='Ibc'")[['panel','negative','support','n','plain_wins','obs_wins','rest_wins','median_gain','sign_p']].round(3).to_string(index=False))
def features():
 return pd.read_csv(T/'trajectories.csv.gz').query("arm=='full'").set_index('oid')
def build(t,a):
 models={}
 for k,g in a.groupby('model'):
  m=g.groupby('oid')[['CC','envelope','Ia','II','Ibc','usable']].mean().loc[t.index]
  m['usable']=m.usable.eq(1);m['Ibc_Ia']=m.Ibc/(m.Ibc+m.Ia)
  m['envelope']=m.Ibc/(m.Ibc+m.II)
  models[k]=m
 return models
def main():
 h=table(T/'roles.csv').query("role=='crossfit'")
 z=pd.read_csv(R/'v101_102j/redshift.csv').set_index('oid')
 h['z']=z.z.where(z.matched)
 t=h.join(features(),rsuffix='_measured')
 v=tax().loc[t.index];t.loc[v.subtype.eq('SN IIP'),'branch']='IIP'
 a=pd.read_csv(T/'axis_scores.csv.gz').query("role=='crossfit' and history=='full' and calibration=='logistic'")
 analyses([(name,g,build(g,a)) for name,g in [('oof',t),('sparse',t[~t.quality])]])
if __name__=='__main__':main()
