from ab import *
from a_spp import post,train
import spp_bridge as b
C=D/'confirmation'
def cuts():
    a,h=before('confirmation/cuts.py','a_spp.py','spp_bridge.py')
    m=pd.read_csv(D/'a_input/roster.csv')
    y=families(a).to_numpy()
    desc=confirmed('a_svi')
    confirmed('a_spp')
    samples,k=post(a,desc)
    assert k.pass_all.equals(pd.read_csv(D/'a_spp/cut_audit.csv').pass_all)
    tr=m.index[m.actual_train&k.pass_all].to_numpy()
    print('train',len(tr),np.bincount(y[tr]))
    assert len(tr)==301 and set(y[tr])==set(range(5))
    # Use a_spp unchanged for the refit and same full held-out roster.
    clf,p,n=train(samples,y,tr,np.arange(924,3688),desc['parameters'])
    clf.best_model.booster_.save_model(str(C/'spcuts.txt'))
    pd.DataFrame(dict(mean=clf.normalization_means,sd=clf.normalization_stddevs)).to_csv(C/'transform.csv',lineterminator='\n')
    write(C/'cuts_development.csv',pd.DataFrame(dict(idx=np.arange(924,3688),SPcuts=p)))
    save(C/'cuts_fit.json',dict(n=len(tr),ids=tr.tolist(),counts=np.bincount(y[tr]).tolist(),per_class=n,hash=digest(C/'spcuts.txt')))
if __name__=='__main__':cuts()
