"""Single-event physical fits. No learned historical classifier scores enter the new models."""
from data import *
import time
from joblib import Parallel,delayed
def fit_one(a,survey,ext,z,zp):
    if str(C) not in sys.path:sys.path.append(str(C))
    from physics import fit_lightcurve
    try:
        result=fit_lightcurve(a,survey,ext,z,zp)
        return result if all(np.isfinite(result[k+'_loss']) for k in ['salt','arn','plateau','cool']) else None
    except (ValueError,ZeroDivisionError,OverflowError,RuntimeError,FloatingPointError):return None

def cached(h,meta,vis):
    if h<14:return {}
    ids=meta.index[meta.source.eq('core')]
    x=pd.read_parquet(C/f'pivot/{h}_base.parquet').loc[ids].copy()
    if h>=30:x.update(pd.read_parquet(C/f'precision/z_{h}_base.parquet'),overwrite=False)
    frames=[x]
    if h>=30:
        for folder,source in [(A,'ZTF 2024 brokers'),(T,'V10 detections')]:
            frames.append(pd.read_parquet(folder/f'fit_{h}.parquet').loc[meta.index[meta.source.eq(source)]])
    x=pd.concat(frames)
    assert x.index.is_unique
    records={}
    for k,r in x.iterrows():
        n=len(prefix(vis[k],h))
        if int(r.obs_n)!=n:continue
        for pre in ['free','known']:
            if pre=='known' and not np.isclose(r.known_salt_z,meta.at[k,'catalog']):continue
            if not all(np.isfinite(r[pre+'_'+m+'_loss']) for m in ['salt','arn','plateau','cool']):continue
            records[(k,pre)]={c[len(pre)+1:]:v for c,v in r.items() if c.startswith(pre+'_')}
    return records

def run():
    meta,vis=data()
    start=time.monotonic()
    with Parallel(n_jobs=4,batch_size=16) as pool:
        for h in [90,30,60,14,7]:
            path=W/f'physical_{h}.parquet'
            if path.exists():continue
            rec=cached(h,meta,vis)
            todo=[];status={}
            for k,r in meta.iterrows():
                v=prefix(vis[k],h)
                if len(v)<4 or np.ptp(v[:,0])<1:
                    status[k]='insufficient'
                    continue
                status[k]='fit'
                for pre,z in [('free',None),('known',r.catalog)]:
                    if pre=='known' and not .0001<=z<=.5:continue
                    if (k,pre) not in rec:todo.append(((k,pre),v,r.survey,[r.ext0,r.ext1],z,r.zp))
            print(h,'new fits',len(todo),'cached',len(rec),flush=True)
            out=pool(delayed(fit_one)(*item[1:]) for item in todo)
            for item,val in zip(todo,out):rec[item[0]]=val
            rows=[]
            for k,r in meta.iterrows():
                row={}
                for pre in ['free','known']:
                    pf=pre if pre=='free' or .0001<=r.catalog<=.5 else 'free'
                    a=rec.get((k,pf)) if status[k]=='fit' else None
                    row[pre+'_status']=status[k] if a is not None or status[k]=='insufficient' else 'failed'
                    if a is not None:row.update({pre+'_'+n:value for n,value in a.items()})
                rows.append(row)
            frame=pd.DataFrame(rows,index=meta.index)
            frame.to_parquet(path)
            print(h,round(time.monotonic()-start,1),frame.known_status.value_counts().to_dict(),flush=True)
if __name__=='__main__':run()

