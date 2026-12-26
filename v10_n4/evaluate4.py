"""Freeze all candidate predictions and operating points before extracting any eligible BTS outcomes."""
from lib4 import *
from match4 import features,build,analyses
from sklearn.metrics import average_precision_score,roc_auc_score
import csv
sys.path.insert(0,str(PP))
from taxonomy import subtype,typ
def freeze():
 lock_data()
 paths=[D4/(k+'.py') for k in 'lib4 axes4 shadow4 gp4 passbands4 anchor4 match4 evaluate4'.split()]
 paths+=[D4/'events.json',PP/'taxonomy.py',T/'H_external.csv.gz',T/'H_visits.csv',T/'shadow.csv.gz',T/'nuisance.csv',T/'trajectories.csv.gz',T/'roles.csv',T/'scale.csv',T/'axis_scores.csv.gz']
 paths+=[R/f'v101_102e/sources/bts{y}.gz' for y in [2024,2025,2026]]
 paths+=list((R/'v101_102l/sources').glob('*.gz'))
 paths+=[R/f'v104c/results/{subdir}/{prefix}{k:02}.{ext}' for k in range(5) for subdir,prefix,ext in [('models','fit','joblib'),('forecasts','fold','npz')]]
 seal('prescore',paths)
def unblind():
 freeze()
 m=table(T/'roster.csv')
 labels=[]
 for y in [2024,2025,2026]:
  with gzip.open(R/f'v101_102e/sources/bts{y}.gz','rt',encoding='utf-8-sig') as file:
   for r in csv.DictReader(file):
    oid=r['ZTFID']
    if oid not in m.index or not 60530<=float(r['peakt'])+57999.5<61344:continue
    lbl=r['type'].strip()
    fam=typ(lbl) if lbl.startswith('SN I') else ''
    branch='IIP' if lbl=='SN IIP' else subtype(lbl)
    labels.append(dict(oid=oid,source_type=lbl,truth=fam or 'unresolved',branch=branch,z=pd.to_numeric(r['redshift'],errors='coerce')))
 lab=pd.DataFrame(labels).set_index('oid')
 assert lab.index.is_unique and set(lab.index)==set(m.index)
 u=m.join(lab);save(u.reset_index(),'outcomes.csv')
 print(pd.crosstab(u.panel,u.truth),u.branch.value_counts(),flush=True)
 return u
def main():
 u=unblind()
 h=table(T/'roles.csv');t=h[(h.role=='crossfit')&~h.quality].copy()
 old=table(P/'ledger.csv').loc[t.index]
 t['panel']='OOF'
 v=pd.read_csv(T/'axis_scores.csv.gz',float_precision='round_trip')
 a=v.query("role=='external'")
 ha=pd.read_csv(T/'H_external.csv.gz')
 metrics_rows=[];matched=[];mix=[];switch=[];alerts=[]
 def record(panel,meta,history,model,cal,k,s,b,native,usable):
  y=meta.truth.eq('Ibc').values;ok=meta.truth.ne('unresolved').values
  p=np.where(usable,np.nan_to_num(s),-1.)
  binary=y[ok];pv=p[ok]
  name=dict(panel=panel,history=history,model=model,cal=cal,rotation=k,budget=b)
  order=np.argsort(np.minimum((meta.trigger+90).values,61375.),kind='stable')
  volume=int(len(meta)*b//1493)
  limited=np.zeros(len(y),bool);limited[order[native[order]][:volume]]=True
  if np.unique(binary).size<2:return
  for rule,call in [('native',native),('capped',limited),('equal_FPR',None)]:
   pred=rankcall(pv,binary,b) if call is None else call[ok]
   r=metrics(binary,pred)
   metrics_rows.append(dict(**name,rule=rule,**r,eligible=len(meta),unsupported=sum(~usable),unknown_calls=sum(call&~ok) if call is not None else np.nan,
    allowable=int(sum(~binary)*b//1410),AUC=roc_auc_score(binary,pv),AP=average_precision_score(binary,pv),brier=np.mean((pv.clip(0,1)-binary)**2)))
   if model=='H' or (model=='rest' and cal=='logistic'):
    for o,truth,flag in zip(meta.index[ok],binary,pred):alerts.append((panel,history,model,k,b,rule,o,truth,flag))
 def evaluate(panel,meta,axis,base,k):
  for b in (32,56):
   if k=='oof':
    p=base.H_p_Ibc.to_numpy();sel=base.H_call.values.astype(bool)
   else:
    p=base.Ibc.to_numpy();sel=base.H_alert.to_numpy(bool)
   record(panel,meta,'H','H','frozen',k,p,b,sel,np.isfinite(p))
  for (hist,model,cal),group in axis.groupby(['history','model','calibration']):
   q=group.set_index('oid').loc[meta.index]
   assert q.index.is_unique
   for b in (32,56):
    record(panel,meta,hist,model,cal,k,q.Ibc.values,b,q['alert'+str(b)].values.astype(bool),q.usable.to_numpy(bool))
 def ensemble(x):
  q=x.groupby(['oid','history','model','calibration'],as_index=False).agg(dict(Ibc='mean',usable='min',cut32='first',cut56='first'))
  for b in [32,56]:q['alert'+str(b)]=q.usable&q.Ibc.gt(q['cut'+str(b)])
  return q
 evaluate('oof',t,v[v.role=='crossfit'],old,'oof')
 for k in range(5):
  mk=t[t.fold.eq(k)];evaluate('oof_'+str(k),mk,v[(v.role=='crossfit')&(v.rotation==k)],old.loc[mk.index],'oof')
 panels={'all':u,'full90':u[u.full90],'censored':u[~u.full90],'2026':u[u.panel.eq('2026')],'late_full':u[u.panel.eq('2026')&u.full90],'early':u[u.panel.eq('earlier')]}
 avg=ensemble(a)
 meanH=ha.groupby('oid').agg({'Ibc':'mean','H_cut':'mean','supported':'min'})
 meanH['H_alert']=meanH.supported&meanH.Ibc.ge(meanH.H_cut)
 for name,m in panels.items():
  if not len(m):continue
  for k in range(5):
   evaluate(name,m,a[a.rotation.eq(k)],ha[ha.rotation.eq(k)].set_index('oid').loc[m.index],str(k))
  evaluate(name,m,avg,meanH.loc[m.index],'mean')
 result=pd.DataFrame(metrics_rows)
 save(result,'performance.csv')
 r=pd.DataFrame(alerts,columns='panel history model rotation budget rule oid positive flag'.split())
 save(r,'decisions.csv.gz')
 for (panel,k,b,rule),q in r.groupby(['panel','rotation','budget','rule']):
  base=q[q.model.eq('H')].set_index('oid')
  for history in ('full','H'):
   g=q[q.model.eq('rest')&q.history.eq(history)].set_index('oid').loc[base.index]
   gain=g.flag&~base.flag;loss=base.flag&~g.flag
   y=base.positive;w=sum(gain&y);l=sum(loss&y)
   switch.append(dict(panel=panel,rotation=k,budget=b,rule=rule,history=history,new_tp=w,lost_tp=l,new_fp=sum(gain&~y),lost_fp=sum(loss&~y),exact_p=binomtest(w,w+l).pvalue if w+l else 1))
 save(pd.DataFrame(switch),'paired_recovery.csv')
 known=u[u.truth.ne('unresolved')].copy();known['fold']=0
 f=features()
 z=known.join(f,rsuffix='_measured')
 frames=[]
 for name,part in [('event_first',z),('chronological',z[z.panel.eq('2026')])]:
  if len(part):frames.append((name,part,build(part,a.query("history=='full' and calibration=='logistic'"))))
 analyses(frames,'external')
 print(result.query("panel in ['all','oof','2026'] and rotation in ['oof','mean'] and rule=='equal_FPR' and cal!='beta' and model!='obs'")[['panel','history','model','budget','TP','FP','Ibc','negative','precision083','AUC']].round(3).to_string(index=False))
if __name__=='__main__':main()
