"""All cohort and intervention summaries are post-prediction diagnostics."""
from build import *
from sklearn.metrics import average_precision_score,roc_auc_score,log_loss
from scipy.stats import binomtest
from scipy.special import logit
def quality(y,p):
 bins=np.minimum((p*10).astype(int),9)
 return sum(abs((p[bins==j]-y[bins==j]).sum()) for j in range(10))/len(y)
def metrics(s,k,t):
 p=s[[k+'_'+cl for cl in ['Ia','II','Ibc']]].to_numpy()
 y=t.truth.map({'Ia':0,'II':1,'Ibc':2}).to_numpy()
 a=y==2;n=~a;cc=y!=0
 auc=lambda y,x:roc_auc_score(y,x) if len(set(y))>1 else np.nan
 r=dict(N=len(t),Ibc=sum(a),Ia=sum(y==0),II=sum(y==1),AP=average_precision_score(a,p[:,2]) if a.any() else np.nan,
   CC=auc(cc,1-p[:,0]),Ibc_II=auc(a[cc],p[cc,2]/p[cc,1:].sum(1)),Brier=((p[:,2]-a)**2).mean(),
   ECE=quality(a,p[:,2]),logloss=log_loss(y,p,labels=[0,1,2]))
 for b in cfg['budget']:
  score=p[:,2]
  r['rank'+str(b)]=at_budget(a,score,int(sum(n)*b/1410))
  level=s[('static' if k in ('broad','sub') else 'fusion_cut')+str(b)]
  c=score>=level
  r['TP'+str(b)]=sum(c&a);r['FP'+str(b)]=sum(c&n)
 return r
def audit():
 tax=table(O/'taxonomy.csv').query("not quality")
 a=pd.read_csv(O/'scores.csv.gz').query("role=='evaluation'")
 z=a.query("kind=='stream' and day==90").set_index('oid').loc[tax.index]
 prior=table(P/'results/event_evidence.csv').loc[tax.index]
 assert (prior.truth==tax.truth).all()
 y=tax.truth.eq('Ibc')
 assert np.array_equal(z.fusion_Ibc>=z.fusion_cut56,prior.full_fusion_call)
 z=z.join(tax[['parent','truth','subtype','branch','status']])
 z['H_alert']=prior.H_call;z['H_Ibc']=prior.H_p_Ibc
 z['additional']=prior.added;z['target52']=prior.target
 records=[];distrib=[]
 def tab(scores,k):
  for label,g in z.groupby('branch'):
   v=scores.loc[g.index].dropna()
   distrib.append(dict(model=k,subtype=label,parents=len(g),scored=len(v),p10=v.quantile(.1),median=v.median(),
    p90=v.quantile(.9),mean=v.mean(),alerts56=z.loc[g.index,k+'_alert'].sum()))
 tab(z.H_Ibc,'H')
 for k in ['broad','sub','fusion','counter']:
  records.append(dict(model=k,**metrics(z,k,tax)))
  z[k+'_alert']=z[k+'_Ibc']>=z['static56' if k in ('broad','sub') else 'fusion_cut56']
  z[k+'_rank']=z[k+'_Ibc'].rank(method='min',ascending=False)
  z[k+'_FP_ahead']=np.searchsorted(np.sort(-z.loc[~y,k+'_Ibc']),-z[k+'_Ibc'],side='right')
  tab(z[k+'_Ibc'],k)
 z['rank_change']=z.counter_rank-z.fusion_rank
 z['removed']=z.fusion_alert&~z.counter_alert
 z['new']=~z.fusion_alert&z.counter_alert
 z['argmax_change']=(z.broad_Ibc>z.broad_Ia)!=(z.sub_Ibc>z.sub_Ia)
 f=z[z.additional&~y];t=z[z.additional&y]
 assert len(f)==41 and len(t)==15
 for name,q in [('counterfactual41',f),('counterfactual15',t)]:
  cols=['parent','truth','subtype','branch','fusion_Ibc','counter_Ibc','fusion_cut56','fusion_rank','counter_rank','rank_change',
   'fusion_FP_ahead','counter_FP_ahead','removed','broad_alert','sub_alert','adjust_Ia','adjust_II','adjust_Ibc']
  write(q[cols].sort_values('rank_change',ascending=False).reset_index(),name+'.csv')
 write(z.reset_index(),'decisions.csv')
 write(pd.DataFrame(records),'models.csv');write(pd.DataFrame(distrib),'distributions.csv')
 print(pd.DataFrame(records).round(4).to_string(index=False))
 print('original 41',f.groupby('branch').removed.agg(['size','sum']).to_dict(),'worse rank',sum(f.rank_change>0))
 print('original 15',t.groupby('branch').removed.agg(['size','sum']).to_dict())
 keep=prior.H_call
 union=[]
 for key in ['broad','sub','fusion','counter']:
  for b in cfg['budget']:
   call=z[key+'_Ibc']>=z[('static' if key in ('broad','sub') else 'fusion_cut')+str(b)]
   c=keep|call
   rank=at_budget(y[~keep].to_numpy(),z.loc[~keep,key+'_Ibc'].to_numpy(),b-int(sum(keep&~y)))+sum(keep&y)
   rel=logit(z[key+'_Ibc'])-logit(z[('static' if key in ('broad','sub') else 'fusion_cut')+str(b)])
   reltp=at_budget(y[~keep].to_numpy(),rel[~keep].to_numpy(),b-int(sum(keep&~y)))+sum(keep&y)
   union.append(dict(model=key,budget=b,unionTP=sum(y&c),unionFP=sum(~y&c),pooled_union_TP=rank,margin_union_TP=reltp,
    named52=sum(c&z.target52),newFP=sum(~keep&~y&call&~prior.full_fusion_call),
    newTP=sum(~keep&y&call&~prior.full_fusion_call)))
 print(pd.DataFrame(union).to_string(index=False));write(pd.DataFrame(union),'preserve_H.csv')
 p=a[a.kind=='no_repeat'].set_index('oid');u=a[a.kind=='with_repeat'].set_index('oid').loc[p.index]
 assert np.array_equal(p.n,u.n) and np.allclose(p.span,u.span)
 c=tax.loc[p.index,['parent','truth','branch']].copy()
 for key in ['broad','sub']:
  c[key+'_before']=np.log(p[key+'_Ibc']/p[key+'_Ia'])
  c[key+'_after']=np.log(u[key+'_Ibc']/u[key+'_Ia'])
  c[key+'_delta']=c[key+'_after']-c[key+'_before']
  c[key+'_up']=(c[key+'_before']<=0)&(c[key+'_after']>0)
  c[key+'_down']=(c[key+'_before']>0)&(c[key+'_after']<=0)
 write(c.reset_index(),'colour_pairs.csv')
 print(c.groupby('truth').agg({'sub_up':'sum','sub_down':'sum','sub_delta':['median','size','mean']}))
 v=table(O/'archive_search.csv').join(z[['sub_Ibc','sub_Ia','counter_alert']])
 e=a[a.kind.isin(['phase_archive','archive90'])].set_index('oid')
 v['archive_sub_Ibc']=e.sub_Ibc;v['archive_sub_Ia']=e.sub_Ia
 v['coverage']=tax.status;v['spectra']=tax.spectra;v['types']=tax[['wise','tns','bts','release']].fillna('-').agg(' | '.join,axis=1)
 reports=pd.read_csv(S/'public_reports.csv',index_col='parent')
 v['tns_report']=v.parent.map(reports.utc);write(v.reset_index(),'residual45.csv')
 q=prior[prior.added].copy()
 q['first_checkpoint']=pd.concat([table(P/'results/false41.csv'),table(P/'results/gains15.csv')]).first_checkpoint
 q['registry_utc']=q.parent.map(reports.utc);q['url']=q.parent.map(reports.url)
 mjd=(pd.to_datetime(q.registry_utc,utc=True)-pd.Timestamp('1858-11-17',tz='UTC')).dt.total_seconds()/86400
 q['public_delay']=mjd-q.trigger
 q['before_public']=q.first_checkpoint.lt(q.public_delay).where(q.public_delay.notna())
 assert q.classification_receipt_mjd.isna().all()
 write(q[['parent','truth','first_checkpoint','registry_utc','public_delay','before_public','classification_receipt_mjd','url']].reset_index(),'public_times.csv')
 host=pd.read_csv(P/'results/context_predictions.csv').query("feature=='site_z' and endpoint=='CC'").set_index('oid')
 host['p_Ibc_given_CC']=z.sub_Ibc/(z.sub_Ibc+z.sub_II)
 host['P_CC_context']=host.added;host['P_CC_photometry']=1-z.sub_Ia
 write(host.reset_index(),'channels.csv')
if __name__=='__main__':audit()
