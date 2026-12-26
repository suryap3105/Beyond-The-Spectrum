"""Measurements on clipped signed detections. No outcome, object ID or absolute epoch as a predictor."""
from common102 import B, D, HOST, BLOCKS, R, curves, context, split, np, pd, json
from astropy.cosmology import Planck13
from numba import njit
from v98_features import seed
import warnings

ORDERS={
 "luminosity":["M_g","M_r","peak_lag","screen_invariant_r"],
 "asymmetry":["g_asym","r_asym","g_half_width","r_half_width","width_ratio"],
 "colour":["gr_0","gr_15","gr_30","change_0_15","change_15_30","bend","change_0_30"],
 "decline":["dm15_g","dm15_r","dm30_r","slope15_45","slope45_75","late_break","r_retention45","g_minus_r_dm15"],
 "onset":["g_first_light","r_first_light","g_power_range","r_power_range","first_light_difference"]}
ENV=["host_gr","host_ri","host_gr_error","host_ri_error","host_Mr","radius","offset_radii","separation","offset_kpc"]
CROSS=["width_lum_g","width_lum_r","lag_gr","r_decline_colour","colour_width","rise_colour","peak_colour_Mr"]
SCHEMA={k:v+[n+"_sigma" for n in v] for k,v in ORDERS.items()}
SCHEMA.update(context=ENV,cross=CROSS)
assert list(SCHEMA)==BLOCKS
N=D["noise_draws"]
@njit(cache=True)
def nights(d):
    # Input must be time sorted. Use inverse-variance means separately by band.
    rows=np.empty((2,len(d),3))
    size=np.zeros(2,np.int64)
    last=np.full(2,-1.e99)
    for t,b0,f,s in d:
        b=int(b0)
        night=np.floor(t)
        if night!=last[b]:
            rows[b,size[b],:]=0.
            size[b]+=1
            last[b]=night
        j=size[b]-1
        w=1./(s*s)
        rows[b,j,0]+=t*w
        rows[b,j,1]+=f*w
        rows[b,j,2]+=w
    for b in range(2):
        for j in range(size[b]):
            rows[b,j,:2]/=rows[b,j,2]
            rows[b,j,2]=1./np.sqrt(rows[b,j,2])
    return rows,size
@njit(cache=True)
def sample(t,f,e,target):
    # No extrapolation, no interpolation over holes longer than ten days.
    j=np.searchsorted(t,target)
    if j<len(t) and abs(t[j]-target)<1.e-7:
        return f[j] if f[j]>=2*e[j] else np.nan
    if j==0 or j==len(t) or t[j]-t[j-1]>10.:return np.nan
    a=(target-t[j-1])/(t[j]-t[j-1])
    val=a*f[j]+(1-a)*f[j-1]
    sd=np.hypot(a*e[j],(1-a)*e[j-1])
    return val if val>=2.*sd else np.nan
@njit(cache=True)
def half(t,f,j,step):
    level=f[j]/2.
    i=j
    while 0<=i+step<len(t):
        k=i+step
        if abs(t[k]-t[i])>10.:break
        if f[k]<=level<f[i]:
            return abs(t[i]-t[j]+(t[k]-t[i])*(level-f[i])/(f[k]-f[i]))
        i=k
    return np.nan
@njit(cache=True)
def first(t,f,e,j,power):
    # First-light extrapolation, conditioned on the assumed rise exponent.
    sx=sy=sxx=sxy=sw=0.
    a=1.e9
    b=-1.e9
    n=0
    for k in range(j):
        x=t[k]-t[j]
        if x < -35 or f[k]<3*e[k] or f[k]>.8*f[j]:continue
        z=(f[k]/f[j])**(1/power)
        w=(f[k]/(e[k]*z))**2
        sx+=w*x
        sy+=w*z
        sxx+=w*x*x
        sxy+=w*x*z
        sw+=w
        n+=1
        a=min(a,x)
        b=max(b,x)
    if n<3 or b-a<3. or sxx*sw<=sx*sx:return np.nan
    slope=(sxy*sw-sx*sy)/(sxx*sw-sx*sx)
    if slope<=0:return np.nan
    x0=(sx-sy/slope)/sw
    if x0>a or x0<a-15. or x0< -45.:return np.nan
    return -x0
@njit(cache=True)
def mag(q):
    return -2.5*np.log10(q) if q>0 else np.nan
@njit(cache=True)
def joint(d,z,dm,ebv,dzdm,key,n):
    np.random.seed(key)
    rows,length=nights(d)
    out=np.full((n+1,29),np.nan)
    times=np.empty((2,len(d)))
    flux=np.empty_like(times)
    err=np.empty_like(times)
    for k in range(n+1):
        step=.001*np.random.normal() if k else 0.
        dust=ebv+(.01*np.random.normal() if k else 0.)
        stretch=1.+max(z+step,0.)
        dist=dm+dzdm*step
        epoch=np.full(2,np.nan)
        peak=np.full(2,np.nan)
        col=np.full(3,np.nan)
        o=out[k]
        for b in range(2):
            L=length[b]
            t=times[b,:L]
            f=flux[b,:L]
            e=err[b,:L]
            scale=10**(.4*dust*(3.30 if b==0 else 2.29))
            j=-1
            for i in range(L):
                t[i]=(rows[b,i,0]-d[0,0])/stretch
                e[i]=rows[b,i,2]*scale
                f[i]=rows[b,i,1]*scale+(e[i]*np.random.normal() if k else 0.)
                if f[i]>=3*e[i] and (j<0 or f[i]>f[j]):j=i
            if j<0:continue
            epoch[b]=t[j]
            peak[b]=f[j]
            o[b]=27.5+mag(f[j])-dist
            rise=half(t,f,j,-1)
            fall=half(t,f,j,1)
            o[4+b]=(fall-rise)/(rise+fall)
            o[6+b]=rise+fall
            o[16+b]=mag(sample(t,f,e,t[j]+15.)/f[j])
            if b==1:
                o[18]=mag(sample(t,f,e,t[j]+30.)/f[j])
                o[22]=sample(t,f,e,t[j]+45.)/f[j]
                o[19]=(mag(o[22])-o[17])/30.
                o[20]=(mag(sample(t,f,e,t[j]+75.)/f[j])-mag(o[22]))/30.
                o[21]=o[20]-o[19]
            o[24+b]=first(t,f,e,j,2.)
            p=first(t,f,e,j,1.5)
            q=first(t,f,e,j,2.5)
            o[26+b]=abs(p-q)
        o[2]=epoch[0]-epoch[1]
        o[8]=o[6]/o[7]
        o[23]=o[16]-o[17]
        o[28]=o[2]-o[24]+o[25]
        if np.isfinite(epoch[1]):
            for j in range(3):
                v=np.full(2,np.nan)
                for b in range(2):
                    L=length[b]
                    v[b]=sample(times[b,:L],flux[b,:L],err[b,:L],epoch[1]+15*j)
                col[j]=mag(v[0]/v[1])
            o[3]=o[1]-2.29/(3.30-2.29)*col[0]
            o[9:12]=col
            o[12]=col[1]-col[0]
            o[13]=col[2]-col[1]
            o[14]=o[13]-o[12]
            o[15]=col[2]-col[0]
    return out

def distances(z):
    z=np.asarray(z,float)
    dm=np.full(len(z),np.nan)
    dz=dm.copy()
    size=dm.copy()
    m=np.isfinite(z)&(z>0)
    if m.any():
        u=z[m]
        dm[m]=Planck13.distmod(u).value
        h=u*.0001
        dz[m]=(Planck13.distmod(u+h).value-Planck13.distmod(u-h).value)/(2*h)
        size[m]=Planck13.kpc_proper_per_arcmin(u).value/60
    return dm,dz,size
def physical(ds,z,ebv,host,base_z):
    dm,dz,size=distances(z)
    values=np.full((len(ds),N+1,29),np.nan)
    for i,d in enumerate(ds):
        if not len(d) or not np.isfinite(z[i]) or z[i]<=0:continue
        a=np.ascontiguousarray(d,dtype=float)
        if not (np.isfinite(a).all() and (a[:,3]>0).all() and np.isin(a[:,1],[0.,1.]).all() and (np.diff(a[:,0])>=0).all()):
            raise ValueError("Bad measurements at "+str(i))
        values[i]=joint(a,z[i],dm[i],ebv[i],dz[i],seed(a[:,:2]),N)
    nom=values[:,0]
    trials=values[:,1:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        q=np.nanquantile(trials,[.16,.84],axis=1)
    sig=(q[1]-q[0])/2.
    sig[(np.isfinite(trials).sum(1)<N//2)|~np.isfinite(nom)]=np.nan
    parts={}
    j=0
    for name,fields in ORDERS.items():
        s=slice(j,j+len(fields))
        parts[name]=np.column_stack([nom[:,s],sig[:,s]])
        j+=len(fields)
    assert j==nom.shape[1]
    gr,ri,r,eg,er,ei,radius,off,sep=host[HOST].to_numpy(float).T
    parts["context"]=np.column_stack([gr,ri,np.hypot(eg,er),np.hypot(er,ei),r-dm-2.29*ebv,radius,off,sep,sep*size])
    # Cross terms derive solely from gr+z, so removals do not reintroduce new measurements.
    a={k:base_z[:,i].astype(float) for i,k in enumerate(B.NAMES)}
    c=a["g_minus_r_0"]
    w=a["r_FWHM"]
    m=a["r_absolute_peak"]+18
    parts["cross"]=np.column_stack([(a["g_absolute_peak"]+18)*a["g_FWHM"],m*w,
           a["g_minus_r_peak_epoch"]*c,a["r_plateau_slope"]*c,a["colour_slope_0_15"]*w,
           a["g_rise_half"]*c,c*m])
    for k,v in parts.items():
        assert len(SCHEMA[k])==v.shape[1] and not np.isinf(v).any()
    return {k:v.astype("f4") for k,v in parts.items()}

def build():
    R.mkdir(exist_ok=True)
    h,x,y,te=B.dataset()
    tr,ref,f,w=split(h,y,te)
    v=curves(h)
    host=context(h.index)
    assert np.array_equal(host.g_r.notna(),h.has_host)
    a=physical([v[i][0] for i in h.index],h.redshift.values,h.MWEBV.values,host,x["z"])
    for k,b in a.items():print(k,b.shape,np.isfinite(b[tr]).any(1).sum(),np.isfinite(b[te]).any(1).sum(),flush=True)
    np.savez_compressed(R/"physical.npz",ids=h.index.to_numpy(str),**a)
    (R/"features.json").write_text(json.dumps(SCHEMA,indent=2))
    pd.DataFrame(dict(id=h.index[tr],parent=h.parent.values[tr],fold=f[tr],weight=w[tr])).to_csv(R/"split.csv",index=False)
if __name__=="__main__":build()
