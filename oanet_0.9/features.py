"""Relative, observer-frame photometry. No catalogue peak or global magnitude in shape."""
import numpy as np
import pandas as pd
from fits import inputs,rng_for,thin
from cohorts import ROOT
from joblib import Parallel,delayed

def local(t,f,e,q,h):
    # Compact Gaussian kernel. No linear extrapolation or filling long gaps.
    d=(t[None,:]-q[:,None])/h
    w=np.exp(-0.5*d*d)*(abs(d)<=1.75)/(e[None,:]**2+.04**2)
    den=w.sum(1)
    w=w/np.where(den>0,den,1)[:,None]
    mu=(w*f).sum(1)
    err=np.sqrt(((w*e)**2).sum(1))
    mu[den==0]=np.nan
    err[den==0]=np.nan
    return mu,err

def shape(x):
    t,b,f,e=x.T
    t=t-t.min()
    peak=np.max(f)
    f=f/peak
    e=e/peak
    out={'obs_n':len(t),'obs_span':float(t.max()),'level_max':peak}
    # Use a red-band clock where available.
    red=np.flatnonzero(b==1)
    ref=red[f[red].argmax()] if len(red) else f.argmax()
    targets=t[ref]+np.array([-15.,-7.,0.,7.,15.,25.,35.,50.,65.])
    curves=[]
    for j in (0,1):
        k=b==j
        s,y,err=t[k],f[k],e[k]
        a='shape_'+str(j)+'_'
        o='obs_'+str(j)+'_'
        out[o+'n']=len(s)
        out[o+'fit_support']=int(len(np.unique(s))>=7)
        val,unc=local(s,y,err,targets,4.)
        curves.append(val)
        for i,v in enumerate(val):
            out[a+str(i)]=v
            out[o+'unc_'+str(i)]=unc[i]
        if not len(s):
            continue
        imax=y.argmax()
        tp=s[imax]
        out['level_'+str(j)]=peak*y[imax]
        out[o+'span']=s[-1]-s[0]
        out[o+'pre']=(s<tp).sum()
        out[o+'post']=(s>tp).sum()
        out[o+'relerr']=np.median(err/y)
        out[o+'gap']=np.diff(s).max() if len(s)>1 else np.nan
        out[o+'snr']=max(y/err)
        out[a+'peak']=y[imax]
        out[a+'time']=tp
        out[a+'skew_time']=np.average(s-tp,weights=y)
        out[a+'start']=y[0]/y[imax]
        out[a+'lag']=tp-t[ref]
        out[a+'peak_width']=np.ptp(s[y>=.5*y[imax]])
        # Log slopes in magnitudes per observer day, measured directly.
        for tag,mask in [('rise',s<tp-2),('early',(s>tp+2)&(s<=tp+25)),('late',s>tp+25)]:
            if mask.any():
                out[a+tag]=np.median(-2.5*np.log10(y[mask]/y[imax])/(s[mask]-tp))
        for lo,hi in [(0,17),(17,40),(25,70)]:
            w=(s>=tp+lo)&(s<=tp+hi)
            if w.sum()>=2 and np.ptp(s[w])>=5:
                tt=s[w]-s[w].mean()
                out[a+'slope'+str(lo)]=-2.5*(tt@np.log10(y[w]))/(tt@tt)
    colour=-2.5*np.log10(curves[0]/curves[1])
    for i,c in enumerate(colour):
        out[f'shape_colour{i}']=c
        if i!=2:
            out[f'shape_change{i}']=c-colour[2]
    # Each blue visit can use its closest red neighbour at most two days away.
    blue=np.flatnonzero(b==0)
    out['obs_pairs']=0
    if len(blue) and len(red):
        d=np.abs(t[blue,None]-t[red])
        j=red[d.argmin(1)]
        ok=np.abs(t[blue]-t[j])<=2
        i,j=blue[ok],j[ok]
        out['obs_pairs']=len(i)
        if len(i):
            col=-2.5*np.log10(f[i]/f[j])
            out['obs_pair_unc']=1.085736*np.median(np.hypot(e[i]/f[i],e[j]/f[j]))
            out['shape_colour_first']=col[0]
            out['shape_colour_med']=np.median(col)
            out['shape_colour_last']=col[-1]
            if np.ptp(t[i])>=7:
                out['shape_colour_rate']=(col[-1]-col[0])/np.ptp(t[i])
    return out

def transform(parent,x,training):
    out=[dict(parent=parent,view='base',**shape(x))]
    if training:
        for j,frac in enumerate([.15,.25,.35,.45]):
            rng=rng_for(f'augment/{parent}/{j}')
            keep=rng.random(len(x))>=frac
            keep[0]=True
            y=x[keep].copy()
            y[:,2]=np.maximum(y[:,3],rng.normal(y[:,2],y[:,3]))
            out.append(dict(parent=parent,view='aug'+str(j),**shape(y)))
    else:
        out.append(dict(parent=parent,view='thin',**shape(thin(x,parent))))
        y=x.copy()
        y[:,2:]*=.5
        out.append(dict(parent=parent,view='half',**shape(y)))
    return out

def main():
    p,groups=inputs()
    rows=Parallel(n_jobs=4,batch_size=128)(delayed(transform)(r.parent,groups[r.parent],r.status=='train')
                                           for r in p.itertuples())
    frame=pd.DataFrame([d for batch in rows for d in batch])
    frame.to_parquet(ROOT/'data/views.parquet',index=False)
    print(frame.groupby('view').size(),len(frame.columns))
if __name__=='__main__':
    main()
