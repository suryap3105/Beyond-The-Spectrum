from base5 import *
from scipy.stats import binomtest
def gates():
 t=pd.read_csv(O/'recovery_comparison.csv');s=pd.read_csv(O/'ranking_stability.csv')
 d=pd.read_csv(O/'repeated_recovery.csv');c=pd.read_csv(O/'calibration_diagnostics.csv')
 a=pd.read_csv(O/'observability_ceiling.csv');b=pd.read_csv(O/'physical_checks.csv')
 rows=[]
 def row(gate,rule,status,reason):
  rows.append(dict(gate=gate,requirement=rule,status=status,reason=reason,advance=False))
 row('physical reference','matched spectra, two reviewers on disputed cases','blocked','0 new Ibc bracketed in roster and 0 completed reviews')
 row('observability','same independently typed A through E parents','blocked','zero complete histories')
 row('CC','preserve colour gain on independent observations','unverified','D and E differ on development parents only')
 row('Ibc-II','positive independently replicated improvement','unverified','no new paired reference Ibc')
 row('peculiar Ia','better discrimination without losing Ibc','unverified','held-out development controls are small')
 row('physical','independent truth, predictive fit, calibrated intervals','failed','no mass ground truth, sparse likelihood coverage below nominal and no reliable family preference')
 p=t[(t.panel=='OOF')&(t.method=='conditional')&(t.rule=='equal_FPR')]
 for r in p.itertuples():
  row('recovery '+str(r.budget),'net gain and no H losses or extra FP','failed' if r.net<=0 or r.lost or r.net_FP>0 else 'development only',f'net {r.net} lost {r.lost} net FP {r.net_FP}')
 for panel in ['OOF','transfer']:
  u=s[(s.method=='conditional')&(s.panel==panel)][['spearman','top1','top2','top4']].median()
  v=d[(d.method=='conditional')&(d.panel==panel)&(d.rule=='equal_FPR')].groupby('budget').net.apply(lambda z:sum(z>0))
  row('stability '+panel,'median rho .90 and overlap .70, 16/20 gains at both caps','failed' if u.iloc[0]<.9 or u.iloc[1:].min()<.7 or v.min()<16 else 'development only',str(u.round(3).to_dict())+' '+str(v.to_dict()))
 v=t[(t.panel=='transfer')&(t.method=='conditional')&(t.rule=='frozen')]
 row('chronology','independent net gain, both upper bounds within budget','failed' if (v.FPR_upper95>v.budget/1410).any() or (v.net<=0).any() else 'unverified','previously studied 2025 events only')
 row('calibration','separate adequate positive and negative counts','blocked','9 calibration Ibc and 295 threshold negatives after exclusions')
 row('identity and time','known exclusions and complete receipt and host coverage','unverified','unknown hosts, attempts and receipts remain')
 row('target','50 of 83 and standardized precision at least .70','unverified','45 evaluable development positives and no qualifying reserve')
 row('scheduler','valid utility and independently reliable forecasts','blocked','opportunities and costs unknown, no deployment')
 row('qualification','at least 100 independent Ibc, representative negatives and all prior gates','blocked','no new qualification cases consumed')
 write(rows,'qualification_gates.csv')
def details():
 a=table(O/'residual_predictions.csv');h=table(O/'roles.csv')
 p=a[a.role=='crossfit'].join(h[['parent','truth','branch']])
 st=pd.read_csv(O/'event_stability.csv').query("panel=='OOF' and method=='conditional'").set_index('oid')
 p=p.join(st[['S32','S56','rank_sd','retrospective_S32','retrospective_S56']])
 y=p.truth.eq('Ibc').values
 for b in (32,56):
  for method in ['H','conditional','residual','evidence']:
   sc=p[method].values;cut=np.sort(sc[~y])[::-1][int(sum(~y)*b//1410)]
   p[method+'_rank'+str(b)]=sc>cut
   p[method+'_margin'+str(b)]=sc-cut
 p['rival']=np.where(p.CC<.5,'weak CC','CC favoured')
 p['negatives_ahead']=np.sum(p.conditional.values[:,None]<=p.conditional.values[~y][None,:],axis=1)
 write(p[y].sort_values('negatives_ahead').reset_index(),'Ibc_audit.csv')
 write(p[~y].sort_values('negatives_ahead').head(60).reset_index(),'negative_audit.csv')
 diag=a[a.role=='diagnostic'].join(h[['parent','branch']]).join(table(T/'roles.csv')[['trigger']])
 m=pd.read_csv(O/'physical_posteriors.csv').query("arm=='full'").set_index('oid')
 e=pd.read_csv(O/'envelope_features.csv').query("arm=='full'").set_index('oid')
 e=e.rename(columns={'cooling_x':'cooling'})
 diag=diag.join(m[['P_SE','P_SE_alt','peak_low','peak_high']]).join(e[['plateau','cooling','shoulder','span','n','r_fade','r_dm15','color','err']])
 write(diag.reset_index(),'case_summary.csv')
def extra():
 h=table(O/'roles.csv');a=table(O/'residual_predictions.csv')
 ext=table(T/'outcomes.csv');ext['truth']=ext.truth.fillna('outside')
 z=ext.join(a[['H32','H56','conditional32','conditional56','equal32','equal56']])
 write(z.groupby(['truth','full90'])[['H32','H56','conditional32','conditional56','equal32','equal56']].sum().reset_index(),'censoring.csv')
 p=a[a.role=='crossfit'].join(h[['parent','truth','branch']])
 y=p.truth.eq('Ibc').values
 out=[]
 for b in (32,56):
  H=rankcall(p.H.values,y,b)
  for method in ['conditional','equal']:
   joint=rankcall(p[method].values,y,b)
   for i in np.where(H!=joint)[0]:
    r=p.iloc[i]
    out.append(dict(method=method,budget=b,oid=p.index[i],parent=r.parent,truth=r.truth,branch=r.branch,action='gained' if joint[i] else 'lost',H=r.H_p,CC=r.CC,envelope=r.env))
 write(out,'swaps.csv')
 # Sensitivity of the observed AP gap to resampling matched parents.
 from sklearn.metrics import average_precision_score
 q=pd.read_csv(O/'response_scores.csv')
 z=table(O/'yse.csv')
 items=[]
 for group in ['envelope','Ibc']:
  f=q.pivot(index='parent',columns='arm',values=group)
  lab=z.loc[f.index,'truth']
  if group=='envelope':f=f[lab!='Ia']
  y=lab.loc[f.index].eq('Ibc').values
  rng=np.random.default_rng(756);tr=np.flatnonzero(y);ng=np.flatnonzero(~y)
  for one,two in [('XY','XYi'),('XYgr','XYgri')]:
   g=f[[one,two]].values
   def ap(v,idx):
    order=np.argsort(-v[idx]);truth=y[idx][order];tp=truth.cumsum()
    return (tp[truth]/(np.flatnonzero(truth)+1)).mean()
   delta=[]
   for _ in range(2000):
    idx=np.r_[rng.choice(tr,len(tr)),rng.choice(ng,len(ng))]
    delta.append(ap(g[:,1],idx)-ap(g[:,0],idx))
   items.append(dict(task=group,before=one,after=two,n=len(y),positive=sum(y),AP_delta=average_precision_score(y,g[:,1])-average_precision_score(y,g[:,0]),lower=np.quantile(delta,.025),upper=np.quantile(delta,.975)))
 write(items,'band_intervals.csv')
def main():gates();details();extra()
if __name__=='__main__':main()
