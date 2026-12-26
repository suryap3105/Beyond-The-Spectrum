from ab import *
from a_spp import train
C=D/'confirmation'
def samples(i,stage):
    p=D/'.temp'/('nested_'+stage)/f'{i}.npz'
    with np.load(p) as w:
        y=w['y']
        row=dict(idx=i,digest=digest(p),draws=len(y),n=int(w['n']),calls=int(w['calls']),seconds=float(w['seconds']))
    assert np.isfinite(y).all() and y.shape[1]==14
    rng=np.random.default_rng([42,int(i)])
    z=y[rng.integers(0,len(y),1000)].copy()
    z[:,[0,2,4,5,6]]=10**z[:,[0,2,4,5,6]]
    z[:,[7,8,9,11,12,13]]=10**z[:,[7,8,9,11,12,13]]*z[:,[0,1,2,4,5,6]]
    z[:,10]+=z[:,3]
    return z.astype(np.float32),y,row
def main():
    a,h=before('a_spp.py','spp_bridge.py','confirmation/train.py')
    m=pd.read_csv(D/'a_input/roster.csv')
    tr=m.index[m.actual_train].to_numpy()
    te=np.arange(924,3688)
    desc=confirmed('a_svi')
    X=np.zeros((3688,1000,14),np.float32)
    logs=[]
    for i in np.r_[tr,te]:
        X[i],_,row=samples(i,'dev')
        logs.append(row)
    assert np.isfinite(X).all()
    print('posteriors ready',len(logs))
    clf,p,n=train(X,families(a).to_numpy(),tr,te,desc['parameters'])
    assert np.isfinite(p).all()
    clf.best_model.booster_.save_model(str(C/'nested.txt'))
    pd.DataFrame(dict(mean=clf.normalization_means,sd=clf.normalization_stddevs)).to_csv(C/'nested_transform.csv',lineterminator='\n')
    write(C/'nested_development.csv',pd.DataFrame(dict(idx=te,nested=p)))
    write(C/'development_fits.csv',pd.DataFrame(logs))
    print(len(p),len(tr),n)
if __name__=='__main__':main()
