"""Regenerate 90-day parameters with the two-start simplex refinement."""
from precision_data import *
from precision_metrics import cohort
from physics import fit_lightcurve

def compute(v,ext,z):
    a=fit_lightcurve(v,'ZTF',ext,refine=True)
    b=fit_lightcurve(v,'ZTF',ext,z,refine=True) if .0001<=z<=.5 else {}
    return {**{'free_'+k:x for k,x in a.items()},**{'known_'+k:x for k,x in b.items()}}

def run(views=('base','extra'),workers=2):
    from extra_training import select
    p=cohort()
    _,c=meta()
    extra,more=select()
    with Parallel(n_jobs=workers,batch_size=40,verbose=5) as pool:
        for tag,d,vis in [('base',p,c),('extra',extra.assign(catalog=extra.z),more),('thin',p.query("status=='later'"),c)]:
            if tag not in views:
                continue
            rows=pool(delayed(compute)(thin(vis[k],k) if tag=='thin' else vis[k],[r.ext0,r.ext1],r.catalog)
                      for k,r in d.iterrows())
            q=pd.DataFrame(rows,index=d.index)
            base=bank(d.index,tag=tag) if tag!='extra' else pd.read_parquet(CACHE/'extra_90.parquet')
            for col in [t for t in q if t.endswith('_loss') and t.count('_')==2]:
                delta=base[col]-q[col]
                assert delta.min()>-1e-8
                print(tag,col,round(delta.median(),5),flush=True)
            q.to_parquet(DEST/f'refined_{tag}.parquet')

if __name__=='__main__':
    run()
