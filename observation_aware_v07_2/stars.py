"""Relative repeatability from disjoint sets of field sources on science frames."""
from common import *
from astropy.io import fits
from scipy.ndimage import maximum_filter
from extract import project,controls
import warnings

def science(tok):
    file=tok+'.fits'
    p=SRC/'comparisons'/file
    if not p.exists():p=SRC/'stamps'/file
    return p

def choose_reference(records,headers):
    # Use depth and image quality, never the forced transient flux.
    ranked=sorted(((-float(headers[r['Obs']]['MAG5SIG']),r['Obs']) for r in records
                  if science(r['Obs']).is_file() and headers[r['Obs']]['MAG5SIG']))
    need(ranked,'no comparison field')
    return ranked[0][1]

def sources(tok,n):
    d,h=fits.getdata(science(tok),header=True,memmap=False)
    from extract import solution
    w=solution(h)
    tx,ty=project(h,controls(n)[:1])[0]
    med=np.median(d)
    sig=max(mad(d),float(h['SKYRMS']))
    y,x=np.where((d==maximum_filter(d,size=9))&(d>med+12*sig))
    peaks=sorted(zip(d[y,x].astype(float),x,y),reverse=True)
    centers=[]
    for count,i,j in peaks:
        if min(i,j,d.shape[1]-i,d.shape[0]-j)<14 or count>.72*h['SATURATE']:continue
        if not 26<math.hypot(i-tx,j-ty)<131:continue
        if any((a-i)**2+(b-j)**2<13**2 and (a!=i or b!=j) and v-med>.15*(count-med) for v,a,b in peaks):continue
        # First moments of an isolated local peak. Reject cosmic rays and broad structure.
        patch=np.maximum(d[j-3:j+4,i-3:i+4].astype(float)-med,0.)
        if not 2.5<patch.sum()/(count-med)<21:continue
        off=patch/patch.sum()
        centers.append([i+off.sum(axis=0)@np.arange(-3,4),j+off.sum(axis=1)@np.arange(-3,4)])
        if len(centers)>=48:break
    need(len(centers)>=2,'insufficient comparison peaks '+tok)
    return w.all_pix2world(np.array(centers),0)

def measure(data,h,xy):
    # Fixed six-pixel radius and a local annulus. Do not apply unverified field tilt terms.
    dy,dx=np.mgrid[-12:13,-12:13]
    x=xy[:,0,None,None];y=xy[:,1,None,None]
    i=dx+np.rint(x).astype(int);j=dy+np.rint(y).astype(int)
    r=(i-x)**2+(j-y)**2
    core=r<=36
    ann=(r>=64)&(r<=121)
    values=data[j.clip(0,len(data)-1),i.clip(0,data.shape[1]-1)].astype(float)
    valid=(i>=0)&(j>=0)&(i<data.shape[1])&(j<len(data))&(values>0)&(values<.82*h['SATURATE'])&np.isfinite(values)
    ax=(1,2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        sky=np.nanmedian(np.where(ann&valid,values,np.nan),axis=ax)
        noise=1.4826*np.nanmedian(np.where(ann&valid,abs(values-sky[:,None,None]),np.nan),axis=ax)
    count=core.sum(axis=ax)
    good_ann=(ann&valid).sum(axis=ax)
    counts=(values*core).sum(axis=ax)-count*sky
    sigma=np.sqrt(np.maximum(counts,0)/float(h['GAIN'])+noise**2*count*(1+1.57*count/good_ann.clip(1)))
    good=(good_ann>=130)&~(core&~valid).any(axis=ax)&(counts>15*sigma)&(sigma>0)
    mag=h['MAGZPT']-2.5*np.log10(np.maximum(1,counts)/h['EXPTIME'])
    return np.where(good,mag,np.nan),np.divide(counts,sigma,out=np.full_like(counts,np.nan),where=good)

def repeatability(resid,groups):
    # The two disjoint source ensembles estimate the same frame shift independently
    # of the transient. This is a diagnostic covariance, conditional on source selection.
    a,b=resid
    valid=np.isfinite(a)&np.isfinite(b)
    ids=np.asarray(groups)
    products=[]
    for k in sorted(set(ids[valid])):
        m=valid&(ids==k)
        products.append((np.median(a[m]),np.median(b[m])))
    x=np.asarray(products)
    if len(x)<3:return len(x),None
    x-=np.median(x,axis=0)
    # Winsorize star shifts only. Do not remove or clip survey flux.
    s=np.maximum(.001,1.4826*np.median(abs(x),axis=0))
    x=np.clip(x,-4*s,4*s)
    return len(x),float(np.cov(x.T,ddof=1)[0,1])

def measure_field(n,b,records,headers):
    ref=choose_reference(records,headers)
    coords=sources(ref,n)
    ids=[r['Obs'] for r in records]
    X=np.full((len(records),len(coords)),np.nan)
    sn=np.full_like(X,np.nan)
    coverage=[]
    for i,t in enumerate(ids):
        p=science(t)
        if not p.is_file():continue
        d,h=fits.getdata(p,header=True,memmap=False)
        a=headers[t]
        need(h['OBSNAME']==h['OBSID']==t and h['SIS-OID']==a['SIS-OID'].removesuffix('.diff')+'.fits'
             and h['FILTER']==b and h['FLATFILE']==a['FLATFILE'] and abs(float(a['MJD-OBS'])-h['MJD-OBS'])<1e-8
             and h['EXPTIME']==float(a['EXPTIME']) and h['MAGZPT']==float(a['MAGZPT']),t+' science association')
        xy=project(h,np.vstack((controls(n)[:1],coords)))
        center=xy[0]
        # Archive cutouts can be cropped at the detector boundary. Check the
        # original CCD coordinates and request position, not the array midpoint.
        expected=[float(records[i][k])+h[c]-5280.5 for k,c in [('x','CRPIX1'),('y','CRPIX2')]]
        need(np.linalg.norm(center-expected)<.25 and np.all(center>=0) and np.all(center<d.shape[::-1])
             and np.linalg.norm(controls(n)[0]-[h['SIS-RA'],h['SIS-DEC']])*3600<.1,'wrong comparison field '+t)
        X[i],sn[i]=measure(d,h,xy[1:])
        coverage.append(t)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        reference=np.nanmedian(X,axis=0)
        residual=X-reference
        scatter=1.4826*np.nanmedian(abs(residual),axis=0)
        stable=(np.isfinite(X).sum(axis=0)>=len(ids)*.5)&(scatter<.15)
        which=np.where(stable)[0]
        split=which[::2],which[1::2]
        # Sparse fields give only a pair diagnostic. Keep it distinct from the
        # multi-source ensembles. Do not relax source quality or coverage.
        sparse=len(which)<4
        minimum=1 if sparse else 2
        sides=[np.where(np.isfinite(X[:,k]).sum(axis=1)>=minimum,np.nanmedian(residual[:,k],axis=1),np.nan) for k in split]
        full=np.nanmedian(residual[:,which],axis=1)
    def num(x):return float(x) if np.isfinite(x) else None
    src=[dict(name=n,band=b,ref=ref,source=j+1,ra=coord[0],dec=coord[1],n=int(np.isfinite(X[:,j]).sum()),
              median_mag=num(reference[j]),mad_mag=num(scatter[j]),ensemble='A' if j in split[0] else 'B' if j in split[1] else 'UNUSED')
         for j,coord in enumerate(coords)]
    phot=[dict(name=n,band=b,obs=t,source=j+1,mag=num(X[i,j]),snr=num(sn[i,j]),residual_mag=num(residual[i,j]))
          for i,t in enumerate(ids) for j in range(len(coords))]
    flat=[headers[t]['FLATFILE'] for t in ids]
    days=[int(r['mid']) for r in records]
    shifts=[dict(name=n,band=b,obs=t,day=days[i],flat=flat[i],file=science(t).name if t in coverage else None,
        usable=int(np.isfinite(X[i,which]).sum()),shift_a=num(sides[0][i]),shift_b=num(sides[1][i]),field_median=num(full[i]))
        for i,t in enumerate(ids)]
    exposures,frame_var=repeatability(sides,ids)
    nd,night_var=repeatability(sides,days)
    nf,flat_var=repeatability(sides,flat)
    # Use an upper sensitivity model with a nonnegative nested decomposition.
    # Fewer than three independent groups cannot estimate that variance component.
    f=max(flat_var or 0.,0.)
    g=max((night_var or 0.)-f,0.)
    v=max((frame_var or 0.)-f-g,0.)
    info=dict(name=n,band=b,reference=ref,detected=len(coords),selected=len(which),requested=len(ids),images=len(coverage),
        paired=exposures,days=nd,flats=nf,frame_cov_mag2=frame_var,night_cov_mag2=night_var,flat_cov_mag2=flat_var,
        flat_sigma_mag=math.sqrt(f),night_extra_mag=math.sqrt(g),exposure_extra_mag=math.sqrt(v),
        mode=('SPARSE_PAIR_STRESS_ONLY' if sparse else 'RELATIVE_STRESS_ONLY') if frame_var is not None else 'INSUFFICIENT')
    print('Field stars',n,b,len(which),exposures,nd,nf,info['flat_sigma_mag'],flush=True)
    return src,phot,shifts,info

def field_calibration(out,admitted,headers):
    output=[[],[],[],[]]
    for (n,b),group in sorted(admitted.items()):
        data=measure_field(n,b,sorted(group,key=lambda r:r['mid']),headers)
        for i,d in enumerate(data):output[i].extend([d] if i==3 else d)
    for k,data in zip(['comparison_sources','comparison_photometry','field_shifts','field_calibration'],output):
        table(out/(k+'.csv'),data)
    return {(r['name'],r['band']):r for r in output[-1]}
