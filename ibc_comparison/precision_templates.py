"""Independent archival SED profile fits. All templates predate the ZTF episodes."""
from precision_library import sources,cache,hashlib,gzip,json
from precision_data import DEST,meta,thin,Parallel,delayed,threadpool_limits
from surfaces import BANDS
import pandas as pd
import numpy as np
import io
from numba import njit
from functools import lru_cache
from scipy.special import logsumexp
from itertools import combinations

def build():
    from astropy.io import fits
    import sncosmo
    from scipy.interpolate import interp1d
    names={'hsiao':'Ia',**sources()}
    digest=json.loads((DEST/'references/manifest.json').read_text())
    native=np.arange(2500.,9801.,10.)
    z=np.arange(0,.351,.01)
    phase=np.arange(-100,201.)
    bank=[]
    for name in names:
        data=gzip.decompress(cache(name).read_bytes())
        assert hashlib.sha256(data).hexdigest()==digest[name]
        if name=='hsiao':
            with fits.open(io.BytesIO(data)) as hd:
                flux=hd[0].data.copy().astype(float)
                h=hd[0].header
                w,t=[h[f'CRVAL{i}']+(np.arange(h[f'NAXIS{i}'])+1-h[f'CRPIX{i}'])*h[f'CDELT{i}'] for i in [1,2]]
        else:
            a=np.loadtxt(io.BytesIO(data))
            t,c=np.unique(a[:,0],return_counts=True)
            assert np.ptp(c)==0
            w=a[:c[0],1]
            flux=a[:,2].reshape(len(t),-1)
            assert np.allclose(w,a[:,1].reshape(len(t),-1))
        sed=np.maximum(0.,interp1d(w,flux,axis=1,bounds_error=False,fill_value=0.)(native))
        curves=[]
        for b in BANDS[:2]:
            fil=sncosmo.get_bandpass(b)
            trans=np.interp((1+z[:,None])*native,fil.wave,fil.trans,left=0,right=0)
            resp=trans*native/np.sum(trans/native,axis=1)[:,None]
            curves.append(sed@resp.T)
        item=np.empty((len(z),2,len(phase)))
        for j in range(len(z)):
            dt=t-t[curves[1][:,j].argmax()]
            for k in range(2):
                item[j,k]=np.interp(phase,dt,curves[k][:,j])*np.clip(1+(phase-dt.min())/5,0,1)**2*np.exp(-np.maximum(0,phase-dt.max())/45)
            item[j]/=item[j].max()
        bank.append(item)
    arr=np.array(bank)
    assert np.isfinite(arr).all()
    np.savez(DEST/'sed.npz',flux=arr,labels=np.array(list(names.values())),names=list(names))
    print(pd.Series(names).value_counts(),flush=True)


@lru_cache(None)
def library():
    with np.load(DEST/'sed.npz') as d:
        return d['flux'],d['labels'],d['names']


@njit(cache=True)
def profiles(bank,x,z,ref):
    # Profile a shared amplitude with a colour grid. Also fit amplitudes independently.
    out=np.zeros((len(bank),6))
    q=min(35.,max(0.,100*z))
    j=min(34,int(q))
    rem=q-j
    yy=0.
    for t,b,y,w in x:
        yy+=y*y*w
    ratios=(1.25,1.,.83,.67,.5,.36)
    for m in range(len(bank)):
        best,free,raw=1.e10,1.e10,1.e10
        best_dt,best_scale,best_c=0.,1.,1.
        for scale in (.78,1.,1.24):
            factor=1./((1+z)*scale)
            for dt in range(-32,33,2):
                aa,bb,ay,by=0.,0.,0.,0.
                for idx in range(len(x)):
                    t=x[idx,0]
                    b=int(x[idx,1])
                    y=x[idx,2]
                    w=x[idx,3]
                    u=min(299.99,max(0.,100+(t-ref-dt)*factor))
                    l=int(u)
                    r=u-l
                    f=(1-rem)*((1-r)*bank[m,j,b,l]+r*bank[m,j,b,l+1])+rem*((1-r)*bank[m,j+1,b,l]+r*bank[m,j+1,b,l+1])
                    if b==0:
                        aa+=f*f*w
                        ay+=y*f*w
                    else:
                        bb+=f*f*w
                        by+=y*f*w
                free=min(free,yy-ay*ay/(aa+1e-16)-by*by/(bb+1e-16))
                raw=min(raw,yy-(ay+by)**2/(aa+bb+1e-16))
                for ratio in ratios:
                    score=yy-(ratio*ay+by)**2/(ratio*ratio*aa+bb+1e-16)+(np.log(ratio)/.38)**2+(np.log(scale)/.28)**2
                    if score<best:
                        best,best_dt,best_scale,best_c=score,dt,scale,ratio
        out[m,0]=max(0.,best)
        out[m,1]=max(0.,free)
        out[m,2]=max(0.,raw)
        out[m,3]=best_dt
        out[m,4]=best_scale
        out[m,5]=best_c
    return out


def shape_features(x,ext,z):
    bank,labels,names=library()
    x=np.asarray(x,dtype=float).copy()
    x[:,0]-=x[0,0]
    x[:,2:]*=10**(.4*np.asarray(ext)[x[:,1].astype(int),None])
    x[:,2:]/=x[:,2].max()
    x[:,3]=1/(x[:,3]**2+.05**2)
    red=np.flatnonzero(x[:,1]==1)
    ref=x[red[x[red,2].argmax()] if len(red) else x[:,2].argmax(),0]
    z=float(z) if .0001<=z<=.5 else .06
    fit=profiles(bank,x,z,ref)
    out={'curve_'+n:np.log1p(v/len(x)) for n,v in zip(names,fit[:,0])}
    groups={'Ia':labels=='Ia','II':np.isin(labels,['II','IIn']),'IIb':labels=='IIb',
            'Ibc':np.isin(labels,['Ib','Ic','Ic-BL']),'Ib':labels=='Ib',
            'Ic':labels=='Ic','broad':labels=='Ic-BL'}
    for k,keep in groups.items():
        val=fit[keep]
        b=val[val[:,0].argmin()]
        for i,col in enumerate(['loss','free','raw']):
            score=np.log1p(val[:,i]/len(x))
            out[k+'_'+col]=score.min()
            out[k+'_'+col+'_avg']=-(logsumexp(-score*5)-np.log(len(score)))/5.
        out[k+'_dt'],out[k+'_scale'],out[k+'_colour']=b[3:]
    for l,r in combinations(['Ia','II','IIb','Ibc'],2):
        for key in ['loss','free','raw','loss_avg']:
            out[l+'_'+r+'_'+key]=out[l+'_'+key]-out[r+'_'+key]
    return out


def one(x,ext,z):
    assisted=shape_features(x,ext,z)
    return {**{'sed_'+k:v for k,v in assisted.items()},
            **{'blind_'+k:v for k,v in shape_features(x,ext,np.nan).items()}}


def run():
    from precision_metrics import cohort
    from extra_training import select
    import sys,precision_templates
    if '--reuse' not in sys.argv:
        build()
    _,c=meta()
    p=cohort()
    extra,more=select()
    with Parallel(n_jobs=4,batch_size=48) as pool:
        for tag,d,vis in [('base',p,c),('extra',extra.assign(catalog=extra.z),more),('thin',p.query("status=='later'"),c)]:
            rows=pool(delayed(precision_templates.one)(thin(vis[k],k) if tag=='thin' else vis[k],[r.ext0,r.ext1],r.catalog)
                      for k,r in d.iterrows())
            q=pd.DataFrame(rows,index=d.index)
            assert np.isfinite(q.values).all()
            q.to_parquet(DEST/f'sed_{tag}.parquet')
            print(tag,q.shape,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
