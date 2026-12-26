"""Only the registered host feature blocks vary relative to Gate E."""
from host import *
import a_cv,joblib
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
def setup_recipe(h,a):
    c=read(pinned(T/'E_CONFIG.json',h['P0prime_config']))
    p=read(pinned(T/'P_CONFIG.json',c['pins']['P_CONFIG.json']))
    rec=confirmed('a_cv')
    for fn,defs in [('fit.py',['learn','margin']),('common.py',['xpart'])]:
        path=pinned(T/'E'/fn,rec['gate_e_copy'][fn])
        tr=a_cv.ast.parse(path.read_bytes())
        tr.body=[b for b in tr.body if isinstance(b,a_cv.ast.FunctionDef) and b.name in defs]
        exec(compile(tr,str(path),'exec'),vars(a_cv))
    f=pd.read_parquet(pinned(R/'physical_90.parquet',p['sha256_R1']['physical_90.parquet']),filters=[('parent','in',a.parent.tolist())]).loc[a.parent].reset_index(drop=True)
    x,sup=a_cv.xpart(f,'free')
    assert len(x.columns)==94 and np.array_equal(sup,pd.read_csv(D/'a_cv/support.csv').supported)
    return p,x,sup
def main():
    a,h=setup('host_fit.py','a_cv.py','LEAK_SCREEN.md')
    checked('leak')
    confirmed('a_input')
    p,x,sup=setup_recipe(h,a)
    train=a.index[a.idx.lt(924)&sup]
    val=a.index[a.idx.ge(924)&sup]
    assert np.array_equal(train,np.flatnonzero(pd.read_csv(D/'a_input/roster.csv').actual_train))
    assert len(train)==893 and len(val)==2763
    labels=families(a)[train]
    feat=pd.read_parquet(D/'leak/host_features.parquet')
    assert a.parent.equals(feat.parent) and feat.timely[924:].all()
    sets={'H1':['redshift','sigma_z','peak_abs','peak_err']}
    sets['H2']=sets['H1']+['gr','luminosity','dlr','missing_host']
    desc=[];scores=pd.DataFrame(dict(idx=a.idx[924:]))
    temp=D/'.temp/host_fit';temp.mkdir(exist_ok=True)
    for arm,cols in sets.items():
        retain=[k for k in cols if feat.loc[train,k].nunique()>1]
        assert len(retain)==len(cols)
        xx=pd.concat([x,feat[retain].add_prefix('host_')],axis=1)
        assert not np.isinf(xx.to_numpy()).any() and xx.columns.is_unique
        for seed in range(82037,82042):
            name=arm+'_'+str(seed)
            model=a_cv.learn(xx.loc[train],labels,'P0prime',seed,p)
            assert list(model['cols'])==list(xx.columns)
            scores.loc[val,name]=a_cv.margin(model,xx.loc[val])
            desc.append(dict(arm=arm,seed=seed,training=len(train),training_ibc=int(labels.eq(1).sum()),eval_support=len(val),features=len(xx.columns)))
            joblib.dump(model,temp/(name+'.joblib'),compress=3)
            print('Locked',name,len(train),len(val))
    out=D/'host_scores';out.mkdir()
    for path in temp.glob('*.joblib'):(out/path.name).write_bytes(path.read_bytes())
    scores.to_parquet(out/'predictions.parquet',index=False)
    write(out/'fit_summary.csv',pd.DataFrame(desc))
    complete(out,blocks=sets,seed_count=5,training_frame=924,supervised=893,evaluation=2764)
if __name__=='__main__':
    with threadpool_limits(1):main()
