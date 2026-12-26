from base5 import *
def measured(d,t0):
 a=d[(d[:,1]==1)&(d[:,2]>=3*d[:,3])]
 t=a[:,0]-t0
 ret=dict(plateau='unobserved',plateau_days=np.nan,shoulder='unobserved',cooling='unobserved')
 if len(t)<3:return ret
 f=a[:,2];m=27.5-2.5*np.log10(f);sigma=1.086*a[:,3]/f
 i=m.argmin();ret.update(r_sampled_max=t[i],r_mag=m[i],r_mag_err=sigma[i])
 def slope(w):
  if w.sum()<3 or np.ptp(t[w])<4:return np.nan
  return np.polyfit(t[w],m[w],1,w=1/sigma[w])[0]
 post=t-t[i];mid=(post>=10)&(post<=50)
 ret.update(rise_mag_day=slope(post<=0),decline_mag_day=slope((post>=0)&(post<=20)),late_mag_day=slope(post>=35))
 if mid.sum()>=5 and np.ptp(post[mid])>=25 and max(np.diff(post[mid]))<16:
  r=slope(mid);ret.update(plateau_slope=r,plateau='present' if abs(r)<.015 else 'absent')
  if ret['plateau']=='present':
   ret['plateau_lower_days']=np.ptp(post[mid]);after=post>50
   if after.any() and min(post[after])-max(post[mid])<10:
    j=np.where(after)[0][0];k=np.where(mid)[0][-1]
    ret['edge_mag_day']=(m[j]-m[k])/(t[j]-t[k])
    if ret['edge_mag_day']>.07:ret['plateau_days']=post[k]-min(post[mid])
 if i>=2 and t[0]<=3 and t[i]>=5 and t[1]<=6:
  j=m[:i].argmax()
  if j and m[j]-m[0]>max(.25,2*np.hypot(sigma[j],sigma[0])) and m[j]-m[i]>.3:
   ret.update(cooling='present',early_prominence=m[j]-m[0],cooling_days=t[j]-t[0],peak_separation=t[i]-t[0])
  elif i>=3 and np.diff(t[:i+1]).max()<4:ret['cooling']='absent'
 if len(post)-i>=5 and post[-1]>20 and np.diff(post[i:]).max()<10:
  rel=m[i:]-np.minimum.accumulate(m[i:][::-1])[::-1];ret['red_rebrightening']=max(rel)
  ret['shoulder']='present' if max(rel)>.25 else 'absent'
 return ret
def construct():
 _,full,lim,*_=joblib.load(N/'observed.joblib')
 small=joblib.load(R/'v101_102j/views.joblib')
 f=pd.read_csv(T/'trajectories.csv.gz')
 h=table(O/'roles.csv');h=h[(~h.quality)&h.role.isin(['crossfit','diagnostic'])]
 a=[]
 for o,r in h.iterrows():
  for arm,d in [('full',full[o]),('H',small[o]['H'])]:
   a.append(dict(oid=o,arm=arm,**measured(d,r.trigger)))
 write(pd.DataFrame(a).merge(f,on=['oid','arm'],validate='1:1'),'envelope_features.csv')
 return h,full,small,lim
if __name__=='__main__':construct()
