"""Save refits for inference. Benchmark results always come from held rows, never these full fold refits."""
from candidate import train_legacy
from pivot_model import *
from phase import load


def save():
    train_legacy()
    p=pd.read_csv(CACHE/'archive_meta.csv',index_col='oid')
    archive=pd.read_parquet(CACHE/'archive.parquet')
    tr=p[p.year<2021]
    for z in [False,True]:
        m=Branch(z,(19,41),'dual').fit(archive.loc[tr.index],tr.y,np.zeros(len(tr)))
        joblib.dump(m,CACHE/f'dual_{z}.joblib',compress=2)
        ref=pd.read_csv(CACHE/('binary_spec.csv' if z else 'binary_none.csv'),index_col='oid')
        np.testing.assert_allclose(m.predict(archive.loc[ref.index])['blend'][:,1],ref.dual,atol=1.e-12,rtol=0)
        print('Verified archive',z,flush=True)
    p,bank=load()
    p['family']=p.truth
    p['label']=p.subtype
    x=pd.read_parquet(CACHE/'phase.parquet').loc[p.index]
    aux=pd.DataFrame(np.column_stack([bank['gr'],bank['post']])[p.row],index=p.index).add_prefix('aux_')
    for z in [False,True]:
        ix=pd.read_csv(CACHE/('folds_z.csv' if z else 'folds_noz.csv'),index_col='oid').index
        m=train([pd.concat([x,aux],axis=1).loc[ix]],p,z,(19,))
        joblib.dump(m,CACHE/f'fusion_{z}.joblib',compress=2)
        print('Saved full fold refit',z,len(ix),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        save()
