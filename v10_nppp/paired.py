from common import *
def average(q):
 return q.groupby(['kind','oid','day'],as_index=False).mean(numeric_only=True)
def two(q,k):
 a=q[q.kind.eq(k+'_a')].set_index('oid');b=q[q.kind.eq(k+'_b')].set_index('oid').loc[a.index]
 return a,b
def comp(a,b,key='sub'):
 x,y=score(a,key),score(b,key)
 q=pd.DataFrame(index=a.index)
 for i,k in enumerate(['Ia','II']):
  q['before_'+k]=x[:,i];q['after_'+k]=y[:,i]
  q['delta_'+k]=y[:,i]-x[:,i]
  q['up_'+k]=(x[:,i]<0)&(y[:,i]>=0)
  q['down_'+k]=(x[:,i]>=0)&(y[:,i]<0)
 q['gain']=decision(y)-decision(x)
 q['became_top']=(x.min(1)<0)&(y.min(1)>=0);q['lost_top']=(x.min(1)>=0)&(y.min(1)<0)
 for budget in BUD:
  s=str(budget);ca=decision(x)>=logit(a['static'+s]);cb=decision(y)>=logit(b['static'+s])
  q['up'+s]=~ca&cb;q['down'+s]=ca&~cb
 return q
def rank(m,t,n):
 cut=np.nextafter(np.sort(m[~t])[::-1][n],np.inf)
 return m>=cut
def main():
 freeze();m=table(out/'panel.csv')
 data=read('measurements.csv.gz')
 q=average(data[data.role.eq('external')]);t=q[q.kind.eq('chron')&q.day.eq(90)].set_index('oid')
 rows=[];effects=[];detail=[];cross=[]
 rng=np.random.default_rng(988)
 for k in ('prefix','anchor','matched','terminal'):
  a,b=two(q,k)
  z=comp(a,b).join(m[['parent','truth','branch','panel']]);z['experiment']=k
  detail.append(z.reset_index())
  for name,mask in [('2025',m.n.gt(0)),('later',m.panel.eq('later')),('undrawn',m.panel.eq('undrawn'))]:
   ind=m.index[mask];base=t.loc[ind];which=z.index.intersection(ind)
   truth=m.loc[ind].truth.eq('Ibc')
   for label,part in z.loc[which].groupby('truth'):
    u=dict(experiment=k,panel=name,truth=label,n=len(part),became_top=sum(part.became_top),lost_top=sum(part.lost_top),median_gain=part.gain.median())
    for c in ['Ia','II']:
     v=part['delta_'+c].values
     w,l=sum(v>1e-10),sum(v< -1e-10)
     lo,hi=np.quantile(np.median(rng.choice(v,size=(3000,len(v))),axis=1),[.025,.975])
     for key,val in dict(up=sum(part['up_'+c]),down=sum(part['down_'+c]),up_pct=100*part['up_'+c].mean(),median=np.median(v),lo=lo,hi=hi,positive=w,negative=l,p=votes(w,l)).items():u[c+'_'+key]=val
    effects.append(u)
   for budget in BUD:
    cut=logit(base['static'+str(budget)])
    for how in ('fixed','rank','scaled_rank'):
     cap=int(budget*len(ind)//1493) if how=='scaled_rank' else budget
     def classify(v):
      p=base.sub_Ibc.copy();p.loc[which]=v.loc[which,'sub_Ibc']
      margin=logit(p)-cut
      return margin>=0 if how=='fixed' else rank(margin,truth,cap)
     l,r=classify(a),classify(b);gain=r&~l;loss=l&~r
     tp=sum(gain&truth);lost=sum(loss&truth)
     rows.append(dict(experiment=k,panel=name,budget=budget,rule=how,cap=cap,eligible=len(which),Ibc=truth.loc[which].sum(),
       tp_a=sum(l&truth),tp_b=sum(r&truth),fp_a=sum(l&~truth),fp_b=sum(r&~truth),new_tp=tp,lost_tp=lost,new_fp=sum(gain&~truth),
       removed_fp=sum(loss&~truth),p=votes(tp,lost)))
     if name=='2025':
      for o in ind[gain|loss]:cross.append(dict(experiment=k,budget=budget,rule=how,oid=o,parent=m.at[o,'parent'],truth=m.at[o,'truth'],branch=m.at[o,'branch'],gain=gain[o],paired=o in which))
 q=pd.DataFrame(effects);s=pd.DataFrame(rows)
 save(pd.concat(detail),'paired_events.csv.gz');save(q,'paired_effects.csv');save(s,'paired_cost.csv');save(pd.DataFrame(cross),'switches.csv')
 print(q.query("panel=='2025' and truth=='Ibc'").round(3).to_string(index=False))
 print(s.query("panel=='2025' and rule!='scaled_rank'").round(3).to_string(index=False))
if __name__=='__main__':main()
