"""Matched day-90 features with parent-specific thinning and missing-interval training views."""
import numpy as np
import pandas as pd
import joblib,hashlib,sys,time
from extend_fetch import OUT,HERE
from extend_spectra import signals
from extend_ia import analyze
from precision_data import bank,thin
from physics import fit_lightcurve
from pivot_model import validate
from threadpoolctl import threadpool_limits

EMPTY=np.empty((0,4))
def data():
    p=pd.read_csv(OUT/'objects.csv',index_col='parent',float_precision='round_trip')
    c=joblib.load(OUT/'visits.joblib')
    f=pd.read_parquet(OUT/'forced.parquet')
    return p,c,{k:g[['dt','band','flux','error']].to_numpy(float) for k,g in f.groupby('parent')}

def degrade(v,k,view):
    if view=='thin':return thin(v,k)
    if view=='base':return v
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256((view+k).encode()).digest()[:8],'little'))
    if view=='sparse':
        keep=rng.uniform(size=len(v))<min(.66,9./len(v))
    elif view=='gap':
        left=rng.uniform(0.,18.)
        days=v[:,0]-v[0,0]
        keep=((days<left)|(days>left+10))&(rng.uniform(size=len(v))>.25)
    else:raise ValueError(view)
    keep[0]=True
    q=v[keep].copy()
    q[:,2]=np.maximum(q[:,3],q[:,2]+rng.normal(size=len(q))*q[:,3]*.5)
    return q

def prepare(v,f):
    if f.size==0:return EMPTY
    if f.ndim!=2 or f.shape[1]!=4 or not np.isfinite(f).all() or (f[:,3]<=0).any() or not np.isin(f[:,1],[0,1]).all():
        raise ValueError('Invalid auxiliary flux')
    if np.any((f[:,0]<-40)|(f[:,0]>90)):raise ValueError('Outside auxiliary window')
    dupe=(abs(f[:,0,None]-(v[:,0]-v[0,0]))<=2/86400)&(f[:,1,None]==v[:,1])
    a=f[~dupe.any(axis=1)]
    a=a[np.lexsort((a[:,3],a[:,0],a[:,1]))]
    return a[np.r_[True,(np.diff(a[:,1])!=0)|(np.diff(a[:,0])>2/86400)]] if len(a) else EMPTY

def one(v,ext,z,f,params=None):
    if params is None:params=fit_lightcurve(v,'ZTF',ext,z)
    zz=params['salt_z']
    a=v.copy()
    a[:,0]-=v[0,0]
    peak=(a[:,2]*10**(.4*ext[a[:,1].astype(int)])).max()
    if len(f):
        a=np.vstack([a,f])
        a[len(v):,3]=np.hypot(a[len(v):,3],.05*peak)
    a[:,2:]*=10**(.4*ext[a[:,1].astype(int),None])
    a[:,2]/=peak
    a[:,2]=a[:,2].clip(-.4,1.6)
    a[:,3]=1./((a[:,3]/peak)**2+.05**2)
    features=analyze(a,params,peak*10**(.4*(23.90006562228223-27.5)))
    out={'ia_'+k:w for k,w in features.items()}
    sig=signals(v,ext,zz if np.isfinite(z) else .06,f)
    out.update({'sed_'+k:w for k,w in sig.items()})
    for model in ['salt','arn','cool','plateau']:
        for h in ['loss','first','last','mae','epoch','bias0','bias1']:
            name=model+'_'+h
            out[name]=params[name]
    for h in ['salt_x1','salt_colour','salt_standard','arn_td','arn_v','arn_mni','arn_fni','plateau_fade',
              'cool_lshock','cool_width','cool_gain','arn_cool_logratio','salt_arn_logratio','arn_plateau_logratio']:
        out[h]=params[h]
    out['rise_shift']=out['cool_epoch']-out['arn_epoch']
    out['contrast']=out['arn_first']-out['cool_first']
    out['log_shock']=np.log(out['cool_lshock']/out['arn_mni'])
    return out

def run(view,modes=('fixed','free')):
    p,c,f=data()
    if view in ['gap','sparse']:p=p[p.status=='train']
    if view=='thin':p=p[p.status=='later']
    cached={}
    if view in ['base','thin']:
        x=bank(p.index[p.source.eq('core')],tag=view)
        for mode in modes:
            pref='known_' if mode=='fixed' else 'free_'
            a=x.filter(regex='^'+pref).rename(columns=lambda v:v[len(pref):])
            cached[mode]=a[a.salt_z.notna()].to_dict('index')
    then=time.monotonic()
    for mode in modes:
        rows=[]
        noflux=[]
        for i,(k,r) in enumerate(p.iterrows()):
            v=degrade(c[k],k,view)
            ext=np.array([r.ext0,r.ext1])
            z=r.catalog if mode=='fixed' else np.nan
            obs=prepare(v,f.get(k,EMPTY))
            params=cached.get(mode,{}).get(k)
            if params is None:params=fit_lightcurve(v,'ZTF',ext,z)
            row=one(v,ext,z,obs,params)
            rows.append(row)
            if mode=='fixed' and view!='thin':
                noflux.append(one(v,ext,z,EMPTY,params) if len(obs) else row)
            if i%1000==0:print(view,mode,i,round(time.monotonic()-then,1),flush=True)
        a=pd.DataFrame(rows,index=p.index)
        assert not np.isinf(a.values).any()
        assert np.median(abs(a.ia_distance-(a.salt_standard+19.3)))<.5
        a.to_parquet(OUT/f'physical_{view}_{mode}.parquet')
        if noflux:pd.DataFrame(noflux,index=p.index).to_parquet(OUT/f'physical_{view}_plain.parquet')
        print(view,mode,a.shape,round(time.monotonic()-then,1),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        for arg in sys.argv[1:] or ['base','sparse','gap','thin']:run(arg)

