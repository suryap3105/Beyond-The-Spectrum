"""Rebuild baseline forests and the sparse and perturbed model input tables."""
from repair.common import *
from fits import inputs,thin,fit_parent
from features import shape
from audit.paths import alternatives
import joblib
from repair.freeze import sha
import json

modes=['base','thin','red_only','depth','blackout','day7','day14','day30','day60','single','matched']
def truncate(x,mode,key):
    t,b,f,e=x.T
    if mode=='base':return x
    if mode=='thin':return thin(x,key)
    if mode=='matched':
        blue,red=np.where(b==0)[0],np.where(b==1)[0]
        i,j=np.where(abs(t[blue,None]-t[red])<=2)
        return x[np.unique(np.r_[blue[i],red[j]])]
    if mode=='single':return x[b==1]
    if mode.startswith('day'):keep=t<=t[0]+int(mode[3:])
    if mode=='depth':keep=f>=8*e
    if mode=='red_only':keep=b==1
    if mode=='blackout':keep=np.floor(t)%21>=7
    keep[0]=True
    return x[keep]

def build(key,x,full):
    result=[]
    for tag in modes:
        a=truncate(x,tag,key)
        # Empty single or paired input is a real absence, no invented point.
        if len(a):
            features=shape(a)
            features.update(epochs=len(np.unique(a[:,0])),quality=np.median(a[:,3]/a[:,2]),
                   last=a[:,0].max()-x[0,0],later_blue=int(((a[:,1]==0)&(a[:,0]>x[0,0])).sum()))
            if tag.startswith('day'):assert features['last']<=int(tag[3:])
        else:features=dict(obs_n=0,obs_span=0,epochs=0,obs_0_n=0,obs_1_n=0,obs_pairs=0,later_blue=0)
        result.append(dict(parent=key,mode=tag,**features))
    return result

def prepare():
    p,light=inputs()
    assert set(light)==set(p.parent) and p.parent.is_unique
    for r in p.itertuples():
        x=light[r.parent]
        assert len(x)==r.n and np.diff(x[:,0]).min(initial=0)>=0
        assert abs(x[0,0]-r.start)<1e-6 and x[-1,0]-x[0,0]<=90
    batches=Parallel(n_jobs=4,verbose=4,batch_size=36)(delayed(build)(k,x,None) for k,x in light.items())
    a=pd.DataFrame([r for g in batches for r in g])
    a.to_parquet(M/'conditions.parquet',index=False)
    save(a[['parent','mode','obs_n','epochs','obs_pairs','last','later_blue']],M/'availability.csv')
    base=a[a['mode']=='base'].set_index('parent')
    v=pd.read_parquet('data/views.parquet').query("view=='base'").set_index('parent')
    np.testing.assert_allclose(base.loc[v.index,v.columns.drop('view')],v.drop(columns='view'),equal_nan=True)
    print('All base views verified',len(base))

def original(p,v,tr,val,folder=None):
    # Column and parent order are the frozen release order.
    a=v[v.parent.isin(tr)]
    b=v[v.view=='base'].set_index('parent').loc[val]
    assert len(a)==5*len(tr) and not tr.intersection(val).size
    rows={};manifest=[]
    for arm in ('Villar','AugJoint','AugShape'):
        g=a[a.view=='base'] if arm=='Villar' else a
        cols=[k for k in g if k.startswith(ARM[arm]) and g[k].notna().any()]
        x,t=encode(g[cols],b[cols])
        y=p.loc[g.parent,'family']
        def run(seed):
            model,prob=forest(x,y,t,seed,3 if arm=='Villar' else 15)
            if folder:
                path=folder/f'{arm}_{seed}.joblib'
                joblib.dump((model,cols,g[cols].median()),path,compress=3)
            return prob
        rows[arm]=np.array(Parallel(n_jobs=4,prefer='threads')(delayed(run)(s) for s in SEEDS))
    rows['OANet']=(rows['AugJoint']+rows['AugShape'])/2
    return rows
def reproduce():
    p,v=matrices()
    frozen=pd.read_csv('results/predictions.csv',float_precision='round_trip')
    rows=[];manifest=[]
    for s in ['ATLAS','ZTF']:
        tr,val=split(p,s,2021)
        dest=M/'weights'/s
        dest.mkdir(parents=True,exist_ok=True)
        a=original(p,v,tr,val,dest)
        truth=frozen[frozen.panel==s].set_index('parent').loc[val]
        out=pd.DataFrame(index=val)
        for arm,scores in a.items():
            for seed,score in zip(SEEDS,scores):
                name=f'{arm}_{seed}'
                out[name]=score
                np.testing.assert_allclose(score,truth[name],atol=1e-12,rtol=0)
                path=dest/(name+'.joblib')
                if path.exists():manifest.append(dict(file=path.as_posix(),sha256=sha(path),arm=arm,survey=s,seed=seed))
            out[arm]=scores.mean(0)
        assert truth.y.equals(p.loc[val].y)
        out['y']=truth.y
        out['survey']=s
        out['year']=p.loc[val].year
        out['Villar_minus_OANet_loss']=(out.Villar-out.y)**2-(out.OANet-out.y)**2
        print(s,len(out),out.Villar_minus_OANet_loss.mean(),flush=True)
        rows.append(out.reset_index())
    save(pd.concat(rows),M/'retrained.csv')
    save(pd.DataFrame(manifest),M/'weights.csv')
    # Verify representative raw curve fits across both statuses. Full re-fit optional below.
    _,light=inputs()
    ids=p.groupby(['survey','status','failed']).head(6).index
    fit=pd.DataFrame([fit_parent(k,light[k]) for k in ids]).set_index('parent')
    pd.testing.assert_frame_equal(fit,pd.read_csv('results/fits_base.csv',index_col='parent').loc[ids],check_exact=False,atol=1e-9)
    save(fit.reset_index(),M/'curve_checks.csv')
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        if 'views' in sys.argv:prepare()
        else:reproduce()
