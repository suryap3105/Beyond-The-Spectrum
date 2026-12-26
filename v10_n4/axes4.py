"""Soft physical axes, both evaluated for every supported event. No test threshold selection."""
from lib4 import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from scipy.optimize import minimize
from itertools import product
BUD=[32,56]
def sky4(q):
 r,d=np.deg2rad(q[['ra','dec']].values.T)
 return np.c_[np.cos(r)*np.cos(d),np.sin(r)*np.cos(d),np.sin(d)]
def split(m):
 h=table(R/'v101s/results/joint_parents.csv')
 t=tax().loc[h.index]
 hosts=table(P/'host_context.csv').loc[t.index]
 dup=hosts.galaxy.notna()&hosts.galaxy.duplicated(False)
 close=cKDTree(sky4(h)).query(sky4(h),2)[0][:,1]*206265<30
 assert set(h.index).isdisjoint(m.index) and set(h.parent).isdisjoint(m.parent)
 nearest=cKDTree(sky4(m)).query(sky4(h))[0]*206265
 assert (nearest>3).all()
 held=dup|close|(nearest<=30)|~t.eligible
 # Remove all shared hosts from fitting and calibration even if in the same fold.
 salt=t.parent.map(lambda v:int(hashlib.sha256(('n4roles-'+v).encode()).hexdigest()[:10],16)%10)
 role=np.select([t.parent.isin(cases),held,salt.lt(2)&~t.quality,salt.lt(4)&~t.quality],
                ['case','quarantine','cal','cut'],'crossfit')
 result=t[['parent','quality','truth','branch','fold','trigger']].copy()
 result['role']=role;result['shared_host']=dup;result['close']=close;result['host_known']=hosts.galaxy.notna()
 result['y']=result.truth.map({'Ia':0,'II':1,'Ibc':2})
 assert not t.index.duplicated().any() and not t.parent.duplicated().any()
 ix=~held
 assert not hosts.galaxy[ix].dropna().duplicated().any()
 save(result.rename_axis('oid').reset_index(),'roles.csv')
 return result
common='n nights span frac_g snr peak rel_start rel_end g_n r_n'.split()
cc='g_rise r_rise g_fade r_fade g_width r_width g_rms r_rms g_slope r_slope lag peak_sd inside'.split()
env='g_rise_rate r_rise_rate g_fade_rate r_fade_rate g_width r_width g_fade r_fade r_dm10 r_dm15 r_dm25 red_rise red_decline red_late asymmetry flatten'.split()
def learn(a,y,tr,axis,arm):
 cols=common+(cc if axis==0 else env)
 if arm!='plain':
  cols+=[arm+'_'+k for k in (['C','mid','dv','rise','post'] if not axis else ['mid','dv','post','rise'])]
  cols+=['cooling'] if axis else []
  cols+=['color','first_color','last_color']
  for v in ['mid','dv','post']:
   k=arm+'_'+v
   a[k+'_unc']=a[k+'_hi']-a[k+'_lo'];cols+=[k+'_unc']
 X=a.reindex(columns=cols).values.astype(float)
 X[~np.isfinite(X)]=np.nan
 if axis:tr=tr&(y>0)
 use=(y>axis).astype(int)
 imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True).fit(X[tr])
 f=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=5,max_features=.65,class_weight='balanced',random_state=206+axis,n_jobs=1)
 f.fit(imp.transform(X[tr]),use[tr])
 return f.predict_proba(imp.transform(X))[:,1].clip(.001,.999)
def scale(v,y,cal,axis,beta):
 pos=(y>axis).astype(float)
 include=cal if not axis else cal&(y>0)
 yy=np.tile(pos[include],len(v))
 a=np.stack([np.log(v),-np.log1p(-v)],axis=2) if beta else logit(v)[:,:,None]
 x=a[:,include].reshape(len(yy),-1)
 def loss(t):
  u=x@t[1:]+t[0]
  return np.sum(np.logaddexp(0,u)-u*yy)/len(v)+np.sum((t[1:]-1)**2)+.1*t[0]**2
 r=minimize(loss,np.r_[0.,np.ones(x.shape[1])],method='L-BFGS-B',bounds=[(-10,10)]+[(.001,8)]*x.shape[1])
 assert r.success
 return expit(a@r.x[1:]+r.x[0]),r.x
def main():
 lock_data()
 m=table(T/'roster.csv');h=split(m)
 q=pd.read_csv(T/'trajectories.csv.gz')
 ids=h.index.append(m.index)
 y=h.y.reindex(ids,fill_value=-1).values
 role=h.role.reindex(ids,fill_value='external').values;fold=h.fold.reindex(ids,fill_value=-1).values
 cal=role=='cal';th=role=='cut';cross=role=='crossfit'
 print(pd.crosstab(h.role,h.truth),flush=True)
 out=[];parameters=[];hold=[]
 for visits in ['H','full']:
  a=q[q.arm.eq(visits)].set_index('oid').loc[ids].copy()
  usable=a.nights.ge(2).values & a.sn3.ge(2).values
  usable[len(h):]&=m.supported.values
  if visits=='H':
   vi=pd.read_csv(R/'v101_102j/visits.csv').query("arm=='H'").set_index('oid')
   usable[:len(h)]&=vi.idx.reindex(h.index,fill_value=0).values>=0
   usable[len(h):]&=pd.read_csv(T/'H_external.csv.gz').query('rotation==0').set_index('oid').loc[m.index].supported.values
  for arm in ['plain','obs','rest']:
   raw=[]
   for k in range(5):
    tr=cross&(fold!=k)&usable
    assert not (tr&(cal|th|(role=='case')|(role=='external'))).any()
    raw.append([learn(a,y,tr,axis,arm) for axis in (0,1)])
   raw=np.asarray(raw)
   for method in ['logistic','beta']:
    pred=[];coef=[]
    for j in (0,1):
     p,w=scale(raw[:,j],y,cal&usable,j,method=='beta');pred.append(p);coef.extend(w)
    cc1,env1=pred;score=cc1*env1
    assert np.allclose((1-cc1)+cc1*(1-env1)+score,1)
    neg=score[:,th&(y!=2)&usable].ravel()
    limits={b:np.sort(neg)[::-1][int(len(neg)*b//1410)] for b in BUD}
    base=dict(history=visits,model=arm,calibration=method,cut32=limits[32],cut56=limits[56])
    parameters.append(dict(**base,cal_n=sum(cal&usable),cut_neg=len(neg)//5,coef=' '.join(map(str,coef))))
    for k in range(5):
     te=(cross&(fold==k))|(role=='external')|(role=='case')|cal|th
     s=pd.DataFrame(dict(**base,oid=ids[te],role=role[te],rotation=k,usable=usable[te],CC_raw=raw[k,0,te],envelope_raw=raw[k,1,te],
        CC=cc1[k,te],envelope=env1[k,te],Ia=1-cc1[k,te],II=cc1[k,te]*(1-env1[k,te]),Ibc=score[k,te]))
     for b in BUD:s['alert'+str(b)]=s.usable&s.Ibc.gt(limits[b])
     out.append(s)
   print(visits,arm,flush=True)
 save(pd.DataFrame(parameters),'scale.csv')
 u=pd.concat(out,ignore_index=True)
 save(u,'axis_scores.csv.gz')
 # Display raw scores for held-out calibration and threshold roles, never count them as evaluation.
 print(u.groupby(['history','model','role']).size().head(10))
if __name__=='__main__':main()
