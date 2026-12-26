"""Read complete model records in two fixed archive prefixes without extracting code."""
from base5 import *
import tarfile,re,csv
from scipy.interpolate import interp1d
from passbands4 import curves,filters,C,FlatLambdaCDM
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from scipy.special import softmax
def read():
 for ext in ('','_extended'):
  n=0
  try:
   with tarfile.open(S/('sedona'+ext+'.part'),'r|gz') as a:
    rec={}
    for f in a:
     if f.isdir():rec={};continue
     if f.name.endswith('sample.txt'):
      rec['parameters']=next(csv.DictReader(io.StringIO(a.extractfile(f).read().decode())))
     if f.name.endswith('lightcurve.out'):rec['lc']=np.loadtxt(a.extractfile(f).read().splitlines())
     if f.name.endswith('spectrum_final.dat'):
      raw=a.extractfile(f).read();m=rec['parameters'];lc=rec['lc']
      if lc.shape[0]!=76 or len(raw)!=31695054:continue
      data=np.frombuffer(raw,offset=14,dtype='S52').reshape(76,-1)
      freq=np.array([float(v.split()[1]) for v in data[0]])
      keep=(freq>2.95e14)&(freq<1.05e15)
      nu=freq[keep]
      # L_nu in CGS. Use original magnitudes for a scale check.
      flux=data[:,keep].copy().view('S13').reshape(76,-1,4)[:,:,2].astype(float)
      L=np.maximum(0,flux[:,::-1])
      w=C/nu[::-1];flam=L*C/w**2
      peak=lc[:,1].argmax();ratio=np.trapz(flam[peak],w)/lc[peak,1]
      assert .001<ratio<1.25,(f.name,ratio,flux.max(),data[0,500])
      props={k:float(v) for k,v in m.items()}
      props.update(model=Path(f.name).parent.name,grid='SEDONA'+ext,optical_fraction=ratio)
      n+=1;yield props,lc,w,flam
  except (tarfile.ReadError,EOFError,tarfile.StreamError):
   pass
  print('complete SEDONA',ext,n,flush=True)
  assert n>10
def build():
 g=np.arange(5,79);wave=np.arange(2900.,9601.,20.)
 meta=[];shapes=[];synthetic=[]
 for prop,lc,w,flam in read():
  f=interp1d(w,flam,axis=1)(wave)
  f=interp1d(lc[:,0],f,axis=0)(g)
  shapes.append(f);meta.append(prop)
  synthetic.append(np.stack([np.interp(g,lc[:,0],lc[:,i]) for i in range(3,8)]))
 print('sed shape',len(meta),flush=True)
 assert hashlib.md5((S/'snec_mags.tar.gz').read_bytes()).hexdigest()=='d57088429a18cd1cb9ba573370d61300'
 with tarfile.open(S/'snec_mags.tar.gz','r|gz') as a:
  for f in a:
   match=re.search('/s([0-9.]+)_magnitudes.dat$',f.name)
   if not match or not 11<=float(match[1])<=18.8:continue
   d=np.loadtxt(a.extractfile(f).read().splitlines(),usecols=[0,1,2])
   temp=np.interp(g,d[:,0]/86400,d[:,1])
   lum=3.828e33*10**(-.4*(np.interp(g,d[:,0]/86400,d[:,2])-4.74))
   # SNEC bolometric and effective temperature, photospheric blackbody approximation.
   x=1.4387769e8/(temp[:,None]*wave)
   shapes.append(lum[:,None]*(15/np.pi**4)*x**4/(wave*np.expm1(x)))
   meta.append(dict(grid='SNEC',model='s'+match[1]))
 m=pd.DataFrame(meta);assert (m.grid=='SNEC').sum()>=3
 print(m.groupby('grid').size(),flush=True)
 m['MHe']=m.total_2/1.98847e33;m['MNi']=m.total_28/1.98847e33
 m['Msum']=m.MHe+m.MNi+m.total_opacity/1.98847e33;m['vmax']=m.max_vel/1e5
 m['group']=m.model.str.split('_').str[0]
 write(m,'physical_grid.csv')
 bands=curves()[:2];z=np.array([.012,.025,.042,.065,.09,.13])
 dl=FlatLambdaCDM(H0=70,Om0=.3).luminosity_distance(z).value*3.08567758e24
 rng=np.random.default_rng(9201);spectra=np.stack(shapes)
 bank=[];par=[]
 for a in [0.,.45]:
  for shift in [-12.,12.]:
   weights=filters(wave,[np.c_[u[:,0]+shift,u[:,1]] for u in bands],z,z*0+a)
   f=np.stack([spectra@w.T for w in weights],axis=2)/(4*np.pi*dl**2*3.631e-31)
   for i,zz in enumerate(z):
    bank.append(f[:,:,:,i]);par.append([zz,a,shift])
 np.savez_compressed(O/'bank.npz',bank=bank,par=par,time=g,mags=synthetic)
def audit():
 d=np.load(O/'bank.npz');u=table(O/'physical_grid.csv').reset_index()
 u=u[u.grid!='SNEC'];groups=u.group.values
 y=u[['Msum','MNi','MHe','vmax']].values
 out=[];details=[]
 for name,idx,step in [('ugriz',range(5),4),('gr',[1,2],4),('gr_sparse',[1,2],6)]:
  X=d['mags'][:,idx,::step]
  if name=='gr_sparse':X=X[:,[0,1,1,0,1,0,1],range(7)]
  X=X.reshape(len(u),-1).clip(-26,-6)
  near=np.zeros_like(y);rf=near.copy();mean=near.copy();interval=near.copy()
  for tr,te in GroupKFold(5).split(X,y,groups):
   assert not set(groups[tr])&set(groups[te])
   loss=((X[te,None,:]-X[None,tr,:])**2).mean(2)
   weights=softmax(-loss/(2*.30**2),axis=1)
   scale=y[tr].std(0)
   rf[te]=RandomForestRegressor(n_estimators=120,min_samples_leaf=2,random_state=809).fit(X[tr],y[tr]/scale).predict(X[te])*scale
   mean[te]=y[tr].mean(0);near[te]=weights@y[tr]
   for j in range(4):
    ix=y[tr,j].argsort();cdf=weights[:,ix].cumsum(1)
    l,h=[y[tr[ix[np.argmax(cdf>=p,axis=1)]],j] for p in [.05,.95]]
    interval[te,j]=(y[te,j]>=l)&(y[te,j]<=h)
  for j,k in enumerate(['Msum','MNi','MHe','vmax']):
   for method,p in [('mean',mean),('likelihood',near),('forest',rf)]:
    out.append(dict(bands=name,parameter=k,method=method,n=len(y),groups=len(set(groups)),R2=r2_score(y[:,j],p[:,j]),MAE=abs(y[:,j]-p[:,j]).mean(),coverage90=interval[:,j].mean() if method=='likelihood' else np.nan))
 write(out,'identifiability.csv')
 print(pd.DataFrame(out).query("bands=='gr_sparse'").round(3).to_string(index=False))
if __name__=='__main__':build();audit()
