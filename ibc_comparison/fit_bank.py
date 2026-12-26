"""Fit every event independently, without access to class or survey split inside the optimizer."""
import joblib
from survey import meta,OUT,np,pd,shape,thin
from physics import fit_lightcurve
from joblib import Parallel,delayed
from phase import load,ROOT
from public import read
from fits import rng_for
from time import perf_counter

CACHE=OUT/'pivot'
CACHE.mkdir(exist_ok=True)


def view(x,k,day,kind):
    x=x[x[:,0]<=x[0,0]+day]
    if kind=='thin':
        return thin(x,k)
    if kind.startswith('aug'):
        rng=rng_for('pivot/'+kind+'/'+k)
        keep=rng.random(len(x))>(.32 if kind=='aug1' else .55)
        keep[0]=True
        x=x[keep].copy()
        x[:,2]=np.maximum(x[:,3],rng.normal(x[:,2],.7*x[:,3]))
    if kind=='half':
        x=x.copy()
        x[:,2:]*=.5
    return x


def features(x,survey,ext,z,zp):
    x=x[np.argsort(x[:,0],kind='stable')]
    # No maximization over late, disconnected seasons for full-curve archives.
    if np.ptp(x[:,0])>135:
        peak=x[x[:,2].argmax(),0]
        x=x[(x[:,0]>=peak-40)&(x[:,0]<=peak+95)]
    a=fit_lightcurve(x,survey,ext,None,zp)
    b=fit_lightcurve(x,survey,ext,z,zp) if .0001<=z<=.5 else {}
    x=x[x[:,2]>0].copy()
    x[:,2:]*=10**(.4*(23.90006562228223-zp+np.asarray(ext)[x[:,1].astype(int),None]))
    s=shape(x)
    s['peakmag']=23.90006562228223-2.5*np.log10(s.pop('level_max'))
    for j in range(2):
        if 'level_'+str(j) in s:
            s['mag'+str(j)]=23.90006562228223-2.5*np.log10(s.pop('level_'+str(j)))
    return {**s,**{'free_'+k:v for k,v in a.items()},**{'known_'+k:v for k,v in b.items()}}


def archive():
    f,c=read('spec',metadata=True)
    ids=sorted(set(f.index[f.year.between(2018,2023)]) &
               set(read('phot')[0].index)&set(read('none')[0].index))
    p=f.loc[ids,['year','y','z','ebv']].copy()
    assert len(p)==1914
    p['survey']='ZTF'
    p['zp']=25.
    p['ext0'],p['ext1']=3.3*p.ebv,2.29*p.ebv
    return p,c


def phase():
    f,_=load()
    v=joblib.load(ROOT/'inputs/visits.joblib')
    p=f[['redshift','MWEBV']].rename(columns={'redshift':'z'}).copy()
    p['ext0'],p['ext1']=3.30*p.MWEBV,2.29*p.MWEBV
    p['survey']='ZTF'
    p['zp']=27.5
    return p,{k:v[k][0] for k in p.index}


def save(pool,p,c,tag,day=None,kind='base'):
    start=perf_counter()
    path=CACHE/(tag+'.parquet')
    rows=pool(delayed(features)(view(c[k],k,day,kind) if day else c[k],
                  row.survey,[row.ext0,row.ext1],row.z,row.zp) for k,row in p.iterrows())
    d=pd.DataFrame(rows,index=p.index)
    assert d.index.is_unique and not np.isinf(d).any().any()
    assert d['free_salt_x1'].notna().all()
    assert d['known_salt_x1'].notna().equals(p.z.between(.0001,.5))
    d.to_parquet(path)
    print(tag,len(d),d.shape,round(perf_counter()-start,1),flush=True)


def run(tasks):
    p,c=meta()
    with Parallel(n_jobs=5,batch_size=48) as pool:
        for task in tasks:
            if task in ('phase','archive'):
                q,v=globals()[task]()
                save(pool,q,v,task)
                if task=='archive':
                    q[['year','y','z']].to_csv(CACHE/'archive_meta.csv',index_label='oid')
            else:
                day,kind=task.split('_')
                keep=p.status.eq('train') if kind.startswith('aug') else p.status.eq('later') if kind in ('thin','half') else np.ones(len(p),bool)
                save(pool,p[keep],c,task,int(day),kind)


if __name__=='__main__':
    import sys
    run(sys.argv[1:] or ['30_base','90_base','phase','archive','30_aug1','30_aug2','90_aug1','90_aug2',
                          '30_thin','90_thin','60_base','60_thin','14_base','90_half'])
