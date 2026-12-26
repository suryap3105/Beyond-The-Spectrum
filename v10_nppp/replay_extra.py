"""Supplement to the predeclared prefix and terminal experiments. Withhold only the first completion at every subsequent look."""
from paired import *
def rescore():
 freeze()
 idx=read('contrasts.csv.gz').query("domain=='test' and kind=='prefix'").set_index('oid')
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 m,d=histories()
 view=[]
 for o,r in idx.iterrows():
  a=d[o];k=int(r['index'])
  for day in days:
   b=a[a[:,0]<=a[0,0]+day]
   if len(b)>k:view.append(dict(kind='removed',phase='external',day=day,**pack(o,np.delete(b,k,0),m.at[o,'ebv'],bank)))
 h,Y,sp,ids=data();_,full,lim,*_=joblib.load(N/'observed.joblib')
 logs=[]
 for o,v in table(O/'residual45.csv').query('earlier>0').iterrows():
  a=full[o]
  g=more(raw(o,h.at[o,'ra'],h.at[o,'dec']),a)
  g=g[(g[:,2]>=3*g[:,3])&(g[:,0]>=a[0,0]-30)&(g[:,0]<a[0,0])]
  g=g[g[:,0]>=a[-1,0]-90]
  if not len(g):continue
  c=np.vstack([g,a])
  logs.append(dict(oid=o,parent=v.parent,extra=len(g),days_earlier=a[0,0]-c[0,0],first_snr=c[0,2]/c[0,3]))
  for key,obs in [('rebase',a),('restored',c)]:
   view.append(dict(kind=key,phase='intervention',day=90,**pack(o,obs,h.at[o,'MWEBV'],bank)))
 save(pd.DataFrame(logs),'earlier.csv')
 scratch=out/'work';scratch.mkdir(exist_ok=True)
 shutil.copyfile(O/'taxonomy.csv',scratch/'taxonomy.csv')
 f=joblib.load(O/'views.joblib')
 joblib.dump(pd.concat([f,pd.DataFrame(view)],ignore_index=True),scratch/'views.joblib',compress=2)
 model.O=scratch;model.write=lambda *args:None
 q=model.fit();ref=old('scores.csv.gz')
 np.testing.assert_allclose(q[q.kind.isin(ref.kind.unique())].fusion_Ibc,ref.fusion_Ibc,atol=2e-6)
 save(q[~q.kind.isin(ref.kind.unique())],'extra.csv.gz')
def replay():
 v=read('extra.csv.gz').query("kind=='removed'")
 m=table(out/'panel.csv');truth=m.truth.eq('Ibc')
 base=read('measurements.csv.gz').query("kind=='chron'")
 cuts=old('sequential_cuts.csv')
 ind=['oid','day','rotation']
 oldbase=base.set_index(ind).copy()
 oldbase.update(v.set_index(ind))
 panels=[oldbase.reset_index(),base]
 rows=[];states=[]
 for b in BUD:
  cap=int(len(m)*b//1493)
  for method in ['fixed','queue','terminal','rank']:
   calls=[]
   for tag,x in zip('AB',panels):
    s=policy.scored(x,cuts,'sub',b).groupby(['oid','day'],as_index=False)[['score','staticcut','timecut','lr','lrcut','n']].mean()
    if method in ('fixed','queue'):
     r=policy.persistent(s,m.trigger,m.classification_receipt_mjd,method,cap)
     r['history']=tag;r['method']=method;r['budget']=b
     states.append(r)
     call=truth.index.isin(r[r.first_alert].oid)
    else:
     r=s[s.day.eq(90)].set_index('oid').loc[m.index]
     margin=logit(r.score)-logit(r.staticcut)
     call=(rank(margin,truth,b) if method=='rank' else margin>=0).to_numpy()
    calls.append(call)
   a,c=calls;up=~a&c;down=a&~c
   rows.append(dict(budget=b,rule=method,TP_A=sum(a&truth),FP_A=sum(a&~truth),TP_B=sum(c&truth),FP_B=sum(c&~truth),
      new_TP=sum(up&truth),lost_TP=sum(down&truth),new_FP=sum(up&~truth),lost_FP=sum(down&~truth),p=votes(sum(up&truth),sum(down&truth)),
      recovered=' '.join(m.parent[up&truth]),lost=' '.join(m.parent[down&truth])))
 save(pd.DataFrame(rows),'replay_cost.csv');save(pd.concat(states),'replay_states.csv.gz')
 print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
 if 'analyse' not in sys.argv:rescore()
 replay()
