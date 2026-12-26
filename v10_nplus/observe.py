"""No redshift, truth, future peak or predicted class required."""
import numpy as np
def observe(d,log_evidence):
 t,b,f,e=d.T
 t=t-t[0]
 ok=f>=3*e
 assert ok.any()
 rise=fall=bracket=0
 widths=[];pairs=[];gr=[];sig=[];z=[]
 for band in (0,1):
  i=np.flatnonzero((b==band)&ok)
  if not len(i):continue
  j=i[np.argmax(f[i])]
  x=(f[j]-f[i])/np.hypot(e[j],e[i])
  u=i[(x>=2)&(t[i]<t[j])]
  v=i[(x>=2)&(t[i]>t[j])]
  if len(u):rise=max(rise,t[j]-t[u[0]])
  if len(v):fall=max(fall,t[v[-1]]-t[j])
  if len(u) and len(v):
   bracket+=1;widths.append(t[v[0]]-t[u[-1]])
  z.append(set((t[i]//5).astype(int)))
 # Disjoint pairs by nearest lag. Only detections with small propagated colour error.
 cand=[]
 for i in np.flatnonzero(ok&(b==0)):
  for j in np.flatnonzero(ok&(b==1)&(abs(t-t[i])<=1)):
   se=1.086*np.hypot(e[i]/f[i],e[j]/f[j])
   if se<=.25:cand.append((abs(t[i]-t[j]),i,j,se))
 used=set()
 for lag,i,j,se in sorted(cand):
  if i in used or j in used:continue
  used.update((i,j));pairs.append(.5*(t[i]+t[j]));gr.append(-2.5*np.log10(f[i]/f[j]));sig.append(se)
 dt=np.ptp(pairs) if len(pairs)>1 else 0
 p=np.argsort(pairs)
 evo=(gr[p[-1]]-gr[p[0]])/dt if dt>=3 else np.nan
 phase=np.unique(np.digitize(t[ok],[3,8,15,30,60]))
 gaps=np.diff(t[ok])
 ll=np.sort(log_evidence)
 return dict(n=len(t),detections=sum(ok),snr=max(f/e),span=t[-1],rise=rise,decline=fall,
  peak='bracketed' if bracket else 'one_sided' if rise or fall else 'unresolved',
  bracket=bracket,width=min(widths,default=np.nan),colours=len(pairs),colour_span=dt,
  repeat=int(dt>=3),first_gr=gr[p[0]] if len(p) else np.nan,gr_rate=evo,
  overlap5=len(set.intersection(*z)) if len(z)==2 else 0,windows=len(phase),
  phase_bins=' '.join(map(str,phase)),max_gap=max(gaps,default=0),
  missing=' '.join(k for k,yes in zip(['rise','peak','decline','colour_change'],[rise,bracket,fall,dt>=3]) if not yes),
  evidence_gap=ll[-1]-ll[-2],weak_separation=bool(ll[-1]-ll[-2]<np.log(3)))
