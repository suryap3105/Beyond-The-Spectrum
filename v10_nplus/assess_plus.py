from nplus_common import *
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def panel():
 vis=pd.read_csv(out/'visits.csv.gz')
 obs=pd.read_csv(out/'observability.csv.gz')
 q=pd.read_csv(out/'scores.csv.gz')
 a=vis.merge(obs,on=['oid','view'],validate='many_to_one').merge(q,on=['oid','view'])
 a=a.join(mapevents()[['group','target']],on='oid')
 a['y']=a.group.map({'Ia':0,'II':1}).fillna(2).astype(int)
 a['loss']=-np.log(a[['p_Ia','p_II','p_Ibc']].values[np.arange(len(a)),a.y])
 a['wrong']=a[['p_Ia','p_II','p_Ibc']].values.argmax(1)!=a.y
 assert not a.duplicated(['oid','model','arm','day']).any()
 return a.sort_values(['oid','day'])

def precision(tp,fp,npos=83,nneg=1410):
 r=cfg['prevalence'];a=r*tp/npos;b=(1-r)*fp/nneg
 return a/(a+b) if a+b else np.nan

def stats(a):
 p=(a.y==2).to_numpy()
 score=a.p_Ibc.to_numpy()
 r=dict(N=len(a),Ibc=sum(p),AP=average_precision_score(p,score),loss=a.loss.mean(),
   AUC_CC=roc_auc_score(a.y!=0,1-a.p_Ia),
   AUC_Ibc_II=roc_auc_score(p[a.y>0],(a.p_Ibc/(a.p_Ibc+a.p_II))[a.y>0]),
   mean_points=a.n.mean(),attempts=a.attempts.sum(),failed=a.failed.sum(),delayed=a.delayed.sum(),
   seconds=a.seconds.sum(min_count=len(a)),median_span=a.span.median(),late=(a.span>=25).sum(),
   bracket=sum(a.bracket>0),repeat=a.repeat.sum(),weak=a.weak_separation.sum())
 for b in cfg['budgets']:
  c=(score>=a['cut'+str(b)]).to_numpy();e=a['ever'+str(b)].to_numpy()
  tp=sum(p&c);fp=sum(~p&c)
  r.update({k+str(b):v for k,v in dict(rankTP=at_budget(p,score,int(sum(~p)*b/1410)),TP=tp,FP=fp,
   precision=precision(tp,fp,sum(p),sum(~p)),everTP=sum(p&e),everFP=sum(~p&e),target=sum(a.target&c)).items()})
 return r

def summary():
 a=panel()
 for b in cfg['budgets']:
  a['ever'+str(b)]=(a.p_Ibc>=a['cut'+str(b)]).groupby([a.oid,a.model,a.arm]).cummax()
 a['equal']=a.oid.isin(a.query("model=='joint' and day==90 and arm in ['A','B','C','D']").groupby('oid').attempts.min().loc[lambda s:s==6].index)
 r=[]
 for label,subset in [('all',a),('180s',a[a.equal&a.arm.isin(list('ABCD'))])]:
  for (key,arm,day),q in subset.groupby(['model','arm','day']):
   r.append(dict(sample=label,model=key,arm=arm,day=day,**stats(q)))
 df=pd.DataFrame(r);write(df,'comparison.csv')
 print(df.query("day==90")[['sample','model','arm','N','Ibc','mean_points','median_span','bracket','repeat','rankTP32','rankTP56','TP32','FP32','TP56','FP56','everTP56','everFP56','target56','AP','loss']].round(3).to_string(index=False))
 write(a,'panel.csv.gz')
 t=a.query("day==90")
 h=scores()['H'];res=[]
 for (key,arm),q in t.groupby(['model','arm']):
  for b in cfg['budgets']:
   u=h.loc[q.oid].decision.to_numpy()==2;c=q.p_Ibc>=q['cut'+str(b)]
   p=q.y==2
   res.append(dict(model=key,arm=arm,budget=b,addTP=sum(p&~u&c),addFP=sum(~p&~u&c),
      lostTP=sum(p&u&~c),removedFP=sum(~p&u&~c),unionTP=sum(p&(u|c)),unionFP=sum(~p&(u|c))))
 write(pd.DataFrame(res),'preserve_H.csv')
 write(t[t.y==2].merge(mapevents()[['parent','subtype']],left_on='oid',right_index=True),'ibc.csv')
 return t

def interval(x,fn=np.mean,n=2000):
 rng=np.random.default_rng(1739)
 vals=np.array([fn(rng.choice(x,len(x))) for _ in range(n)])
 return np.quantile(vals,[.025,.975])

def difficulty(t):
 # Predict OOF loss, never type. Keep all views of the same physical parent together.
 results=[]
 for label,df in [('A',t[t.arm=='A']),('ABCD',t[t.arm.isin(list('ABCD'))]),('F',t[t.arm=='F'])]:
  df=df[df.model=='joint'].copy()
  base=pd.get_dummies(df[['y','fold','arm']].astype(str),dtype=float).to_numpy()
  quality=np.c_[base,np.log(df.snr),np.log1p(df.attempts),df.failed,df.delayed]
  counts=np.c_[np.log(df.n),np.log(df.detections),df.n,df.detections]
  phase=np.c_[np.log1p(df[['span','rise','decline','max_gap','colour_span']]),df[['bracket','windows','overlap5','repeat','colours']]]
  for response in ('loss','wrong'):
   y=df[response].to_numpy(float);ids=df.oid.to_numpy()
   err={}
   for name,x in [('quality',quality),('count',np.c_[quality,counts]),('time',np.c_[quality,phase]),('both',np.c_[quality,counts,phase])]:
    pred=np.zeros(len(df))
    for tr,te in GroupKFold(5).split(x,y,ids):
     pred[te]=make_pipeline(StandardScaler(),Ridge(alpha=20)).fit(x[tr],y[tr]).predict(x[te])
    if response=='wrong':pred=pred.clip(0,1)
    err[name]=pd.Series((y-pred)**2,index=ids).groupby(level=0).mean()
   for first,second in [('quality','count'),('quality','time'),('count','both'),('time','both')]:
    x=err[first]-err[second];lo,hi=interval(x.to_numpy())
    results.append(dict(sample=label,outcome=response,base=first,plus=second,before=err[first].mean(),after=err[second].mean(),
       delta=x.mean(),percent=100*x.mean()/err[first].mean(),low=lo,high=hi))
 write(pd.DataFrame(results),'difficulty.csv')
 pairs=[]
 for key in ('joint','fusion'):
  v=t[t.model==key];a=v.query("arm=='A'").set_index('oid')
  for arm in 'BCDF':
   u=v[v.arm==arm].set_index('oid').loc[a.index]
   for name,flag in [('all',a.n>0),('matched_n',(u.n==a.n)&(u.view!=a.view)),('180s',a.equal)]:
    if arm=='F' and name=='180s':continue
    if not flag.any():continue
    l=(u.loss-a.loss)[flag].to_numpy()
    low,high=interval(l)
    pairs.append(dict(model=key,arm=arm,sample=name,N=len(l),Ibc=sum(a.y[flag]==2),mean_delta=l.mean(),low=low,high=high,
       gain_bracket=sum((u.bracket[flag]>0)&(a.bracket[flag]==0)),gain_repeat=sum((u.repeat[flag]>0)&(a.repeat[flag]==0))))
 write(pd.DataFrame(pairs),'paired_loss.csv')

def rank_ci(t):
 # Stratified paired bootstrap of the entire pooled threshold calculation, including score ties.
 rows=[]
 for key in ['joint','fusion']:
  df=t[t.model==key];a=df.pivot(index='oid',columns='arm',values='p_Ibc')
  y=df.drop_duplicates('oid').set_index('oid').loc[a.index].y.to_numpy()==2
  pos=a.to_numpy()[y];neg=a.to_numpy()[~y]
  rng=np.random.default_rng(1739)
  for b in cfg['budgets']:
   values=[]
   for _ in range(1200):
    p=pos[rng.integers(0,len(pos),len(pos))]
    f=neg[rng.integers(0,len(neg),len(neg))]
    values.append((p>np.partition(f,len(f)-1-b,axis=0)[len(f)-1-b]).sum(0))
   values=np.array(values)
   for col,arm in enumerate(a.columns):
    diff=values[:,col]-values[:,a.columns.get_loc('A')]
    lo,hi=np.quantile(diff,[.025,.975])
    rows.append(dict(model=key,arm=arm,budget=b,vs_A_low=lo,vs_A_high=hi))
 write(pd.DataFrame(rows),'rank_uncertainty.csv')

if __name__=='__main__':
 t=summary();difficulty(t);rank_ci(t)
