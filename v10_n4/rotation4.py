"""Reconstruct the previous score exactly. Cross each component on identical histories."""
from lib4 import *
sys.path.insert(0,str(PP))
import model
from build import data,roles,cfg
from itertools import product,combinations
from sklearn.metrics import roc_auc_score
def binary(z):
 return z[...,2]-np.logaddexp(z[...,0],z[...,1])
def main():
 lock_data()
 h,y,sp,ids=data()
 x=joblib.load(Q/'views.joblib').query("kind=='chron'").copy()
 panel=table(Q/'panel.csv')
 assert x.oid.nunique()==1143 and not set(panel.index)&set(table(T/'roster.csv').index)
 n=len(x);native=model.calibrate;components=[];coef=[];pri=[];seedcmp=[]
 def capture(parts,ca,truth,prior):
  p,w=native(parts,ca,truth,prior)
  if len(parts)==3:
   components.append(np.stack([a[-n:] for a in parts],axis=2));coef.append(w);pri.append(np.log(prior))
  return p,w
 def altforest(x0,truth,tr,seed):
  a=originaltree(x0,truth,tr,seed)
  if len(x0)>len(h):
   b=originaltree(x0,truth,tr,cfg['seed'])
   seedcmp.append([a[-n:],b[-n:]])
  return a
 originaltree=model.ratio_forest;model.ratio_forest=altforest
 originalrank=model.class_rank
 def altrank(x0,truth,sub,tr,seed):
  a,w=originalrank(x0,truth,sub,tr,seed);b=originalrank(x0,truth,sub,tr,cfg['seed'])[0]
  seedcmp[-1].append(model.centered(np.c_[-b[-n:],np.zeros(n)]))
  return a,w
 model.class_rank=altrank
 model.write=lambda *args:None;model.calibrate=capture
 full=model.fit(x);q=full.query("role=='external'").copy()
 ref=pd.read_csv(Q/'measurements.csv.gz').query("kind=='chron'")
 assert list(ref.oid)==list(q.oid)
 np.testing.assert_allclose(ref.sub_Ibc,q.sub_Ibc,atol=2e-6)
 a=np.stack(components);w=np.stack(coef);p=np.stack(pri)
 delta=q[['adjust_Ia','adjust_II','adjust_Ibc']].values.reshape(5,n,3)
 fixed=a.copy()
 for j,s in enumerate(seedcmp):fixed[j,:,:,0]=s[1];fixed[j,:,:,2]=s[2]
 def logits(i,j,k,base=a):
  return base[i]@w[j,3:]+w[j,:3]+p[k]+delta[i]
 raw=binary(a.mean(3)+p[:,None,:]+delta)
 q['raw_logit']=raw.ravel()
 for i,c in enumerate(['forest','template','pair']):q[c+'_contrast']=binary(a[:,:,:,i]).ravel()
 q['calibrated_logit']=logit(q.sub_Ibc)
 q['rank']=q.groupby(['rotation','day']).sub_Ibc.rank(method='min',ascending=False)
 q['raw_rank']=q.groupby(['rotation','day']).raw_logit.rank(method='min',ascending=False)
 for b in [32,56]:q['selected'+str(b)]=q.sub_Ibc>=q['static'+str(b)]
 save(q[['oid','rotation','day','n','span','raw_logit','raw_rank','forest_contrast','template_contrast','pair_contrast','calibrated_logit','sub_Ibc','rank','static32','static56','selected32','selected56']],'rotation_looks.csv.gz')
 peak=q.loc[q.groupby(['rotation','oid']).sub_Ibc.idxmax()].copy()
 peak['peak_rank']=peak.groupby('rotation').sub_Ibc.rank(ascending=False,method='min')
 save(peak[['oid','rotation','day','n','span','raw_logit','sub_Ibc','peak_rank','static32','static56','selected32','selected56']],'rotation_events.csv.gz')
 meta=[];train=[];taxonomy=tax()
 for k in range(5):
  np.testing.assert_allclose(expit(binary(logits(k,k,k))),q[q.rotation.eq(k)].sub_Ibc,atol=1e-7)
  tr,ca,th,te=roles(k,h)
  for name,m in [('train',tr),('calibration',ca[sp[ca]]),('threshold',th[sp[th]])]:
   z=taxonomy.loc[h.index[m]]
   train.append(dict(rotation=k,role=name,n=len(z),Ibc=sum(y[m]==2),sparse=sp[m].sum(),median_nights=h.nights.iloc[m].median(),**z.branch.value_counts().to_dict()))
  meta.append(dict(rotation=k,**dict(zip(['b0','b1','b2','forest','template','rank'],w[k])),prior=np.exp(p[k,2]),**{s:q[q.rotation.eq(k)][s].iloc[0] for s in ['static32','static56']}))
 save(pd.DataFrame(meta),'coefficients.csv');save(pd.DataFrame(train).fillna(0),'training_mix.csv')
 y0=panel.truth.eq('Ibc').reindex(x.oid.drop_duplicates()).values
 assert np.array_equal(x.oid.to_numpy().reshape(-1,6)[:,0],x.oid.drop_duplicates().values)
 cells=[];summ=[];controls=[];ranks=[]
 for b in [32,56]:
  cuts=np.array([logit(z['static'+str(b)]) for z in meta])
  values=np.empty((5,5,5,5))
  for i,j,k in product(range(5),repeat=3):
   v=binary(logits(i,j,k)).reshape(-1,6).max(1)
   for l,c in enumerate(cuts):
    r=metrics(y0,v>=c);values[i,j,k,l]=r['FP']
    cells.append(dict(budget=b,model=i,calibration=j,prior=k,threshold=l,**r))
  # Descriptive balanced factorial variance. Include interactions, no assumption of independent training data.
  total=values.var();names=['model','calibration','prior','threshold']
  effects={}
  for size in [1,2,3,4]:
   for axes in combinations(range(4),size):
    var=values.mean(axis=tuple(i for i in range(4) if i not in axes)).var()
    effects[axes]=var-sum(m for key,m in effects.items() if set(key)<set(axes))
    summ.append(dict(budget=b,term='*'.join(names[i] for i in axes),percent=100*effects[axes]/total))
  for i in range(5):
   for name,param,prior,c,base in [('original',w[i],p[i],cuts[i],a),('common_cut',w[i],p[i],np.median(cuts),a),('common_scale',w.mean(0),p.mean(0),cuts[i],a),('common_both',w.mean(0),p.mean(0),np.median(cuts),a),('common_seed_both',w.mean(0),p.mean(0),np.median(cuts),fixed)]:
    v=binary(base[i]@param[3:]+param[:3]+prior+delta[i]).reshape(-1,6).max(1)
    controls.append(dict(budget=b,rotation=i,variant=name,auc=roc_auc_score(y0,v),rankTP=sum(rankcall(v,y0,b)&y0),**metrics(y0,v>=c)))
    if name=='original' and b==56:ranks.append(pd.Series(v).rank())
 save(pd.DataFrame(cells),'factorial.csv');save(pd.DataFrame(summ),'variance.csv')
 c=pd.DataFrame(controls);save(c,'common_scale.csv')
 cor=pd.concat(ranks,axis=1).corr()
 save(cor.reset_index(),'rank_correlations.csv')
 print(c[c.budget.eq(56)].groupby('variant').agg({'FP':['min','max'],'rankTP':['min','max'],'auc':['min','max']}))
 print(pd.DataFrame(summ).query('budget==56').round(2).to_string(index=False))
 print(cor.round(3))
if __name__=='__main__':main()
