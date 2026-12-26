from confirmation.clear import *
import ast,joblib,sys
from threadpoolctl import threadpool_limits
def load_recipe():
    for fn,defs in [('fit.py',['margin']),('common.py',['xpart'])]:
        path=pinned(T/'E'/fn,read(D/'a_cv/receipt.json')['gate_e_copy'][fn])
        tr=ast.parse(path.read_bytes())
        tr.body=[b for b in tr.body if isinstance(b,ast.FunctionDef) and b.name in defs]
        assert len(tr.body)==1
        exec(compile(tr,str(path),'exec'),globals())
def main(which):
    register()
    verify(C/'prefix')
    load_recipe()
    m=pd.read_parquet(C/'prefix/eligible.parquet')
    ids=m.parent.tolist()
    import pyarrow.parquet as pq
    path=R/'physical_90.parquet'
    cols=['parent']+[n for n in pq.ParquetFile(path).schema.names if n.startswith('free_')]
    f=pd.read_parquet(path,columns=cols,filters=[('parent','in',ids)]).loc[ids].reset_index(drop=True)
    x,ok=xpart(f,'free')
    assert len(x.columns)==94
    if which=='P0':
        models={'P0':T/'E/fit/P0prime.joblib'}
    else:
        assert which=='hosts'
        verify(C/'hosts')
        h=pd.read_parquet(C/'hosts/features.parquet')
        assert m.parent.equals(h.parent) and h.timely.all()
        models={arm:D/f'host_scores/{arm}_82037.joblib' for arm in ['H1','H2']}
    w=m[['idx']].copy();w['support']=ok;w['status']=f.free_status
    for arm,path in models.items():
        v=x
        if arm!='P0':
            terms=read(D/'host_scores/receipt.json')['blocks'][arm]
            v=pd.concat([v,h[terms].add_prefix('host_')],axis=1)
        model=joblib.load(path)
        assert model['recipe']=='P0prime' and model['seed']==82037 and list(v)==model['cols']
        checkpoint=D/'.temp'/('margin_'+arm+'.npy')
        if not checkpoint.exists():
            scores=margin(model,v.loc[ok])
            with checkpoint.open('xb') as stream:np.save(stream,scores)
        w.loc[ok,arm]=np.load(checkpoint)
    out=C/('scores_'+which);out.mkdir()
    w.to_parquet(out/'raw.parquet',index=False)
    seal(out,parents=len(w),supported=int(ok.sum()),models={k:digest(p) for k,p in models.items()})
    print(which,w.status.value_counts().to_dict())
if __name__=='__main__':
    with threadpool_limits(1):main(sys.argv[1])
