from common import *
def derive(o,d,ebv,z,gen,detail,draws=80):
 pair=pairs(d)
 r=d[(d[:,1]==1)&(d[:,2]>=3*d[:,3])]
 if not pair or not len(r):return []
 t,i,j=np.array(pair).T;i=i.astype(int);j=j.astype(int)
 g=d[i];b=d[j]
 known=np.isfinite(z) and 0<z<.5
 if not known:z=0
 c=-2.5*np.log10(g[:,2]/b[:,2])-(EXT[0]-EXT[1])*ebv
 sigma=1.086*np.hypot(g[:,3]/g[:,2],b[:,3]/b[:,2])
 lag=abs(g[:,0]-b[:,0])
 err=np.hypot(sigma,.05*lag)
 # Redshift ±0.003 and 10 percent MW reddening are common per-parent sensitivity perturbations.
 zz=np.maximum(0,gen.normal(z,.003 if known else 0,draws))
 rr=gen.normal(r[:,2],r[:,3],(draws,len(r)))
 ind=rr.argmax(1);peak=r[ind,0]
 lo=r[np.maximum(0,ind-1),0];hi=r[np.minimum(len(r)-1,ind+1),0]
 peak=peak+gen.uniform(-np.minimum(5,(peak-lo)*.5),np.minimum(5,(hi-peak)*.5))
 phase=(t[None,:]-peak[:,None])/(1+zz[:,None])
 colours=gen.normal(c,err,(draws,len(t)))-gen.normal(0,.1*ebv*(EXT[0]-EXT[1]),(draws,1))
 pk=r[r[:,2].argmax()]
 ok=pk[2]-r[:,2]>=2*np.hypot(pk[3],r[:,3])
 bracket=bool((ok&(r[:,0]<pk[0])).any() and (ok&(r[:,0]>pk[0])).any())
 for k in range(len(t)):
  detail.append(dict(oid=o,mjd=t[k],C=c[k],sigma=sigma[k],lag=lag[k],phase=np.median(phase[:,k]),phase_std=phase[:,k].std(),bracket=bracket,known_z=known))
 if not bracket or not known:return []
 result=[]
 for lab,mask in [('rise',phase< -5),('peak',abs(phase)<=5),('decline',phase>5)]:
  if not mask.any():continue
  n=mask.sum(1);w=mask/err**2;w/=w.sum(1,keepdims=True).clip(1e-20)
  center=(w*phase).sum(1);u=phase-center[:,None]
  cm=(w*colours).sum(1);v=colours-cm[:,None]
  dt=np.max(np.where(mask,phase,-1e5),1)-np.min(np.where(mask,phase,1e5),1)
  xx=(w*u**2).sum(1);xy=(w*u*v).sum(1)
  s=xy/xx.clip(1e-12);quad=u**2-xx[:,None]
  z2=quad-u*((w*u*quad).sum(1)/xx.clip(1e-12))[:,None]
  var=(w*z2**2).sum(1)
  acc=2*(w*z2*v).sum(1)/var.clip(1e-12)
  row=dict(oid=o,regime=lab,z=z,median_phase=np.median(center[n>0]),peak_sd=peak.std())
  for tag,x,good in [('C',cm,n>0),('V',s,(n>=2)&(dt>=2)),('A',acc,(n>=3)&(dt>=4)&(var>.25))]:
   row[tag+'_support']=good.mean()
   if good.mean()>=.6:row[tag],row[tag+'_lo'],row[tag+'_hi']=np.quantile(x[good],[.5,.025,.975])
  result.append(row)
 return result
def main():
 freeze()
 h,Y,sp,ids=data();m,curves=histories()
 _,full,*_=joblib.load(N/'observed.joblib')
 t=table(O/'taxonomy.csv')
 z=pd.read_csv(R/'v101_102j/redshift.csv').set_index('oid')
 zs=z.z.where(z.matched).reindex(h.index)
 ext_z=pd.to_numeric(m.redshift,errors='coerce')
 detail=[];rows=[];log=[];gen=np.random.default_rng(9765)
 for o in [*h.index,*m.index]:
  ext=o in m.index
  d=curves[o] if ext else full[o]
  dust=m.at[o,'ebv'] if ext else h.at[o,'MWEBV']
  red=ext_z[o] if ext else zs[o]
  k=m.at[o,'branch'] if ext else t.at[o,'branch']
  label='II' if k in groups[1] else k
  v=derive(o,d,dust,red,gen,detail)
  log.append(dict(oid=o,source='2025' if ext else ('dev_sparse' if o in ids else 'dev_dense'),group=label,
    z=red,n=len(d),snr=np.median(d[:,2]/d[:,3]),first_snr=d[0,2]/d[0,3],span=np.ptp(d[:,0]),max_gap=np.diff(d[:,0]).max() if len(d)>1 else np.nan,
    pairs=len(pairs(d)),adequate_phase=bool(v),eligible=ext or bool(t.at[o,'eligible'])))
  rows.extend(v)
 status=pd.DataFrame(log);save(status,'coverage.csv');save(pd.DataFrame(detail),'colour_data.csv.gz')
 a=pd.DataFrame(rows).merge(status.drop(columns='z'),on='oid')
 save(a,'derivatives.csv.gz')
 a=a[a.eligible].copy();a['domain']=np.where(a.source=='2025','2025','dev')
 output=[]
 for subset,v in [('all',a),('z_le_005',a[a.z<=.05]),('z_gt_005',a[a.z>.05])]:
  for (domain,k,regime),g in v.groupby(['domain','group','regime']):
   row=dict(domain=domain,subtype=k,regime=regime,subset=subset,n=len(g))
   for stat in 'CVA':
    x=g[stat].dropna().values
    row['n'+stat]=len(x)
    if len(x):
     row[stat]=np.median(x)
     if len(x)>=3:row[stat+'_lo'],row[stat+'_hi']=np.quantile(np.median(gen.choice(x,(1000,len(x))),axis=1),[.025,.975])
   output.append(row)
 q=pd.DataFrame(output);save(q,'colour_summary.csv')
 print(q.query("subset=='all' and domain=='dev' and subtype in ['normal','91bg','Iax','Ib','Ic','Ic_BL','II']")[['subtype','regime','nC','C','nV','V','V_lo','V_hi','nA','A']].round(4).to_string(index=False))
if __name__=='__main__':main()
