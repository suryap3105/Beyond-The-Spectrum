"""External, label-free temporal encoder and spectral-template student."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from cohorts import P,OUT,R,I,joblib,shape,roster,stable,xyz,ARC
from physical import EXT
import warnings
from sklearn.exceptions import ConvergenceWarning


def pool(out,h,external):
    # Only unlabelled inputs, never unknowns treated as negatives.
    s=R/'v101s/results'
    frame=pd.read_csv(s/'frame.csv.gz',index_col='object_id')
    guard=pd.read_csv(I/'identity_records.csv.gz',low_memory=False)
    yse=pd.read_csv(out/'yse_screen.csv',index_col='oid')
    other=pd.concat([pd.read_csv(R/'v101_102e/results'/f'reserve_{role}.csv',
             usecols=['object_id','ra','dec'],index_col='object_id') for role in ['train','test','cut','cal']])
    tree=cKDTree(xyz(pd.concat([guard[['ra','dec']],h[['ra','dec']],other,yse[['ra','dec']]]).dropna()))
    keep=(tree.query(xyz(frame))[0]>ARC)&~frame.index.isin(set(h.index)|set(guard.object_id)|set(other.index))
    s0=joblib.load(s/'stream.joblib')
    curves={o:s0[o] for o in frame.index[keep] if o in s0 and len(s0[o])>=5}
    curves.update(external)
    assert not set(h.index)&set(curves)
    return curves


def temporal(d):
    # Only visible flux determines normalization. Preserve time, band, noise and missingness.
    t,b,f,e=d.T
    scale=max(np.median(e)*3,np.max(np.abs(f)),1.)
    u=np.zeros((8,5))
    j=np.linspace(0,len(t)-1,min(8,len(t))).astype(int)
    u[:len(j)]=np.c_[np.log1p(t[j]-t[0])/4,b[j],f[j]/scale,np.log1p(e[j]/scale),np.ones(len(j))]
    return np.r_[u.ravel(),np.log(scale)/10,np.log1p(len(t))/5]


def encode(out,pool,X):
    # Self supervision from noisy irregular prefixes, no input spectra or transient labels.
    rng=np.random.default_rng(P['seed'])
    rows=[];ids=[]
    for o,d in pool.items():
        d=d[:60]
        i=rng.integers(2,len(d))
        groups=[(d[:i],d[i],0),(np.delete(d,i,axis=0),d[i],1)]
        other=d[d[:,1]!=d[i,1]]
        if len(other)>1:groups.append((other,d[i],2))
        for a,y,kind in groups:
            scale=max(np.max(np.abs(a[:,2])),np.median(a[:,3])*3,1)
            query=[(y[0]-a[0,0])/30,y[1],kind/2.]
            rows.append(np.r_[temporal(a),query,np.arcsinh(y[2]/scale)])
            ids.append(o)
    rows=np.array(rows)
    hold=np.array([stable(o)%10==0 for o in ids])
    x=rows[:,:-1];y=rows[:,-1]
    scaler=StandardScaler().fit(x[~hold]);x=scaler.transform(x).clip(-5,5)
    net=MLPRegressor((48,16),activation='tanh',batch_size=128,random_state=P['seed'],max_iter=60,alpha=.05)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        net.fit(x[~hold],y[~hold])
    def latent(z):
        for w,b in zip(net.coefs_[:2],net.intercepts_[:2]):
            z=np.tanh(z@w+b)
        return z
    info=[]
    for k,kind in enumerate(['next','masked','crossband']):
        j=hold&(rows[:,-2]==k/2)
        info.append(dict(task=kind,train_events=len(set(np.array(ids)[~hold])),held_events=len(set(np.array(ids)[hold])),
             examples=sum(j),mae=np.mean(abs(net.predict(x[j])-y[j])),
             constant_mae=np.mean(abs(y[j]-np.median(y[~hold&(rows[:,-2]==k/2)]))),epochs=net.n_iter_))
    pd.DataFrame(info).to_csv(out/'ssl_audit.csv',index=False)
    pd.DataFrame(dict(oid=list(pool),hold=[stable(o)%10==0 for o in pool])).to_csv(out/'ssl_pool.csv',index=False)
    # Set all query fields to their training means for a fixed encoding.
    return latent(np.c_[((X-scaler.mean_[:-3])/scaler.scale_[:-3]).clip(-5,5),np.zeros((len(X),3))])


def distill(out,X,pool):
    z=np.load(out/'bank.npz')
    bank=z['flux'][:,60:,:2]
    q=pd.read_csv(out/'draws.csv')
    classes=np.eye(3)[q.label]
    # Four spectral-window contrasts, reference phase and a simulated expansion parameter.
    target=np.c_[classes,z['teacher'],np.column_stack([q.fam==f for f in ['Ib','Ic','IcBL']])]
    target[:,8]=np.where(q.label==1,np.mean(target[q.label!=1,8]),target[:,8])
    rng=np.random.default_rng(P['seed'])
    cad=list(pool.values());inputs=[]
    for _ in range(3):
        for grid in bank:
            d=cad[rng.integers(len(cad))][:rng.integers(2,8)]
            t=(d[:,0]-d[0,0]).clip(0,90);b=d[:,1].astype(int)
            f=grid[np.rint(t).astype(int),b]
            err=np.maximum(50,d[:,3])
            # Random censoring after the simulated trigger. Known nontriggers do not become positives.
            flux=f+rng.normal(size=len(f))*err
            ok=flux>=3*err
            ok[0]=True
            inputs.append(temporal(np.c_[t,b,flux,err][ok]))
    teacher=ExtraTreesRegressor(n_estimators=96,max_features=.65,min_samples_leaf=5,random_state=137,n_jobs=1)
    teacher.fit(np.array(inputs),np.tile(target,(3,1)))
    v=teacher.predict(X)
    assert np.allclose(v[:,:3].sum(1),1)
    return v


def signals(out):
    h,Y,sp,_=roster()
    histories,full,limits,dense,ys,external=joblib.load(out/'observed.joblib')
    extra=pool(out,h,external)
    print('Unlabelled parents',len(extra),flush=True)
    groups=[('initial',histories),('full',full),('masked',{o:v[1] for o,v in dense.items()}),
          *[(arm,{o:v[arm] for o,v in ys.items()}) for arm in ('B','C')]]
    X=[];rows=[]
    frame=pd.read_csv(out/'matched.csv',index_col='oid')
    for arm,g in groups:
        for o,d in g.items():
            ebv=h.at[o,'MWEBV'] if o in h.index else frame.at[o,'ebv']
            a=d.copy()
            a[:,2:]/=10**(-.4*EXT[d[:,1].astype(int),None]*ebv)
            X.append(temporal(a))
            rows.append(dict(oid=o,arm=arm,**shape(a)))
    X=np.asarray(X)
    ss=encode(out,extra,X)
    student=distill(out,X,extra)
    t=pd.DataFrame(rows)
    for j in range(ss.shape[1]):t['ssl'+str(j)]=ss[:,j]
    for j in range(student.shape[1]):t['student'+str(j)]=student[:,j]
    assert not t.duplicated(['oid','arm']).any()
    t.to_csv(out/'features.csv',index=False,float_format='%.10g')
    print('Feature views',len(t),flush=True)


if __name__=='__main__':signals(OUT)
