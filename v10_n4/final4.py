from lib4 import *
def main():
 p=pd.read_csv(T/'performance.csv')
 print(p.query("panel=='oof' and history=='full' and rule=='equal_FPR' and cal=='logistic'")[['model','budget','TP','FP','FPR','precision083']].to_string(index=False))
 q=pd.read_csv(T/'rotation_looks.csv.gz')
 y=table(Q/'panel.csv').truth.eq('Ibc')
 z=[]
 for k,w in q[q.day.eq(90)].groupby('rotation'):
  for b in [32,56]:
   hit=w['selected'+str(b)].values
   z.append(dict(rotation=k,budget=b,**metrics(y.loc[w.oid].values,hit)))
 save(pd.DataFrame(z),'previous_day90.csv')
 old=pd.DataFrame(z)
 print(old.groupby('budget').FP.agg(['min','max']))
 # Keep actual coverage distinct from an inferred score on unsupported GP draws.
 a=pd.read_csv(T/'trajectories.csv.gz')
 h=table(T/'roles.csv');m=table(T/'outcomes.csv')
 rows=[]
 for arm,u in a.groupby('arm'):
  g=u.set_index('oid')
  for key,ix in [('full_development',h.index),('OOF_sparse',h.index[(~h.quality)&h.role.eq('crossfit')]),('OOF_sparse_Ibc',h.index[(~h.quality)&h.role.eq('crossfit')&h.truth.eq('Ibc')]),('priority',h.index[h.role.eq('case')]),('new',m.index),('new_90',m.index[m.full90])]:
   v=g.loc[ix]
   rows.append(dict(arm=arm,sample=key,n=len(v),**v[['rest_mid','rest_post','rest_dv','flatten','asymmetry']].count().to_dict()))
 s=pd.DataFrame(rows);save(s,'coverage.csv')
 print(s.to_string(index=False))
 # Fixed operating point comparison on identical historical parents, including a paired discordance test.
 w=q[q.day.eq(90)].groupby('oid').mean(numeric_only=True).loc[y.index]
 j=pd.read_csv(T/'historical_scores.csv.gz').groupby('oid').mean(numeric_only=True).loc[y.index]
 r=pd.read_csv(T/'scale.csv').query("history=='full' and model=='rest' and calibration=='logistic'").iloc[0]
 paired=[]
 for b in [32,56]:
  for name in ['frozen','equal_FPR']:
   if name=='frozen':
    before=w.sub_Ibc>=w['static'+str(b)];after=j.usable.eq(1)&j.Ibc.gt(r['cut'+str(b)])
   else:
    before=rankcall(w.sub_Ibc.values,y.values,b);after=rankcall(j.Ibc.where(j.usable.eq(1),-1).values,y.values,b)
   win=sum(y&after&~before);lost=sum(y&~after&before)
   paired.append(dict(mode=name,budget=b,TP_old=sum(y&before),FP_old=sum(~y&before),TP_new=sum(y&after),FP_new=sum(~y&after),gained=win,lost=lost,p=binomtest(win,win+lost).pvalue if win+lost else 1))
 save(pd.DataFrame(paired),'historical_paired.csv');print(pd.DataFrame(paired).to_string(index=False))
if __name__=='__main__':main()
