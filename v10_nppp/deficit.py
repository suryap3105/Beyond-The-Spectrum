from common import *
def main():
 freeze()
 h,y,sp,ids=data();z=table(O/'decisions.csv');u=table(O/'residual45.csv')
 actual=z.truth.eq('Ibc')&~z.H_alert&z.fusion_Ibc.lt(z.fusion_cut56)
 assert actual.sum()==59 and set(z.index[actual&z.target52])==set(u.index)
 f=joblib.load(O/'views.joblib')
 f=f[f.kind.eq('stream')&f.day.eq(90)].set_index('oid')
 prior=[];host=pd.DataFrame(index=h.index,columns=['Ia','II'],dtype=float)
 co=pd.read_csv(P/'results/thresholds.csv').query("model=='fusion'").set_index('fold')
 g=table(N/'hosts.csv').loc[h.index]
 for k in range(5):
  tr,ca,th,te=roles(k,h)
  counts=np.bincount(y[tr[sp[tr]]],minlength=3)
  p=(counts+1)/(counts.sum()+3)
  prior.append(dict(rotation=k,Ia=p[0],II=p[1],Ibc=p[2],train_n=counts.sum()))
  gt=tr[g.active.values[tr]]
  w=ratio_forest(matrix(g,['gr','ri','rmag','radius','offset','sb','z'],gt),y,gt,cfg['seed']+k)
  w*=np.where(g.active,g.confidence.fillna(0),0)[:,None]*co.loc[k,'coef6']
  host.iloc[te]=w[te,2,None]-w[te,:2]
 q=pd.DataFrame(prior).set_index('rotation');save(q.reset_index(),'priors.csv')
 a=z[actual].copy()
 a['named45']=a.index.isin(u.index)
 a['rival']=np.where(a.fusion_Ia>=a.fusion_II,'Ia','II')
 a['track']=u.track;a['spectra']=u.spectra
 a=a[['parent','branch','rotation','n','span','named45','rival','track','spectra','fusion_Ia','fusion_II','fusion_Ibc','fusion_cut32','fusion_cut56']]
 v=score(a,'fusion');p=q.loc[a.rotation]
 logp=np.log(p.Ibc.values[:,None]/p[['Ia','II']].values)
 a['flip_gap']=-v.min(1);a['host_active']=g.active
 a['host_silent']=expit(decision(v-host.loc[a.index].values))
 ctx=table(O/'channels.csv')
 a['independent_site_delta']=logit(ctx.added)-logit(ctx.baseline)
 a['site_only_p']=expit(decision(v+np.c_[a.independent_site_delta,np.zeros(len(a))]))
 for j,cl in enumerate(['Ia','II']):
  a['raw_ll_'+cl]=f.ll2-f['ll'+str(j)]
  a['logodds_'+cl]=v[:,j];a['prior_logodds_'+cl]=logp[:,j]
  a['L_'+cl]=v[:,j]-logp[:,j]
  a['existing_host_delta_'+cl]=host[cl]
 for b in BUD:
  s=str(b);cut=logit(a['fusion_cut'+s])
  joint=cut-logit(a.fusion_Ibc);a['alert_gap'+s]=joint
  a['required_BF'+s]=np.exp(joint)
  margins=logit(z.fusion_Ibc)-logit(z['fusion_cut'+s])
  neg=~z.truth.eq('Ibc');fixed=(neg&z.H_alert).sum()
  other=margins[neg&~z.H_alert].sort_values(ascending=False)
  edge=np.nextafter(other.iloc[b-fixed],np.inf)
  a['rank_margin_cut'+s]=edge;a['rank_gap'+s]=edge-margins
  a['negatives_ahead'+s]=[int((other>=margins.at[o]).sum()) for o in a.index]
  a['positions_short'+s]=a['negatives_ahead'+s]-(b-fixed)
  a['rank_p_cut'+s]=expit(cut+edge)
  a['class_and_policy_gap'+s]=np.maximum.reduce([a.flip_gap,joint,a['rank_gap'+s]])
  for j,cl in enumerate(['Ia','II']):
   key=cl+'_'+s
   a['tau_'+key]=cut-logp[:,j]
   a['D_'+key]=a['tau_'+key]-a['L_'+cl]
   room=np.exp(-cut)-np.exp(-v[:,1-j])
   a['conditional_tau_'+key]=-np.log(room.where(room>0))-logp[:,j]
   a['conditional_D_'+key]=(a['conditional_tau_'+key]-a['L_'+cl]).fillna(np.inf)
   a['other_blocks_'+key]=room.le(0)
 save(a.reset_index(),'deficit59.csv')
 a=a[a.named45].sort_values('alert_gap56')
 save(a.reset_index(),'deficit45.csv')
 print(a.rival.value_counts(),a[['alert_gap32','alert_gap56','rank_gap56','positions_short56','flip_gap','required_BF56']].describe().round(3).to_string())
 print(a[['parent','rival','fusion_Ibc','fusion_cut56','D_Ia_56','D_II_56','alert_gap56','rank_gap56','positions_short56']].head(7).round(3).to_string(index=False))
if __name__=='__main__':main()
