"""Exploratory same-data ablation after the frozen test. No new test thresholds or scheduling."""
from lib4 import *
from axes4 import common,cc,env,scale
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from analysis4 import paired
def main():
 h=table(T/'roles.csv');a=pd.read_csv(T/'trajectories.csv.gz').query("arm=='full'").set_index('oid').loc[h.index]
 y=h.y.values
 ok=a.nights.ge(2).values&a.sn3.ge(2).values
 u=pd.read_csv(T/'axis_scores.csv.gz').query("role=='crossfit' and history=='full' and calibration=='logistic'")
 rest=u.query("model=='rest'").set_index('oid')
 cv=h.role.eq('crossfit');cal=h.role.eq('cal').values&ok
 results=[];scores=[]
 for name,extra in [('single',['color']),('levels',['color','first_color','last_color','rest_C'])]:
  logits=[]
  for j in [0,1]:
   cols=common+(cc if not j else env)+extra
   x=a[cols].values.astype(float);x[~np.isfinite(x)]=np.nan
   raw=[]
   for k in range(5):
    train=cv.values&(h.fold.values!=k)&ok
    if j:train&=y>0
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True).fit(x[train])
    q=imp.transform(x)
    f=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=5,max_features=.65,class_weight='balanced',random_state=206+j,n_jobs=1)
    f.fit(q[train],(y[train]>j).astype(int))
    raw.append(f.predict_proba(q)[:,1].clip(.001,.999))
   p,_=scale(np.array(raw),y,cal,j,False)
   logits.append(p[h.fold.values,np.arange(len(h))])
  m,e=logits
  v=pd.DataFrame(dict(CC=m,envelope=e,Ibc=m*e,Ia=1-m,oid=h.index,model=name)).set_index('oid').loc[rest.index]
  scores.append(v.reset_index())
  for tag,mask in [('sparse',cv&~h.quality),('all',cv)]:
   for axis in ['CC','envelope','Ibc_Ia']:
    use=mask&ok
    if axis=='envelope':use&=h.y.gt(0)
    elif axis=='Ibc_Ia':use&=h.y.ne(1)
    ids=h.index[use];target=h.y.loc[ids].values>(0 if axis=='CC' else 1)
    def val(t):
     g=t.loc[ids]
     return (g.Ibc/(g.Ibc+g.Ia) if axis=='Ibc_Ia' else g[axis]).values
    results.append(dict(panel=tag,baseline=name,axis=axis,**paired(target,val(v),val(rest))))
  print(name,flush=True)
 save(pd.concat(scores),'static_oof.csv.gz')
 s=pd.DataFrame(results);save(s,'static_vs_dynamic.csv')
 print(s[s.panel=='sparse'].round(4).to_string(index=False))
if __name__=='__main__':main()
