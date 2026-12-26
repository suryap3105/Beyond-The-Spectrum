"""Shared, strictly inductive development splits and score evaluation."""
from pathlib import Path
import sys
G=Path(__file__).resolve().parent
sys.path.insert(0,str(G.parent))
from controls import *
from sklearn.metrics import f1_score
from scipy.special import softmax,expit,logit
from scipy.optimize import minimize_scalar
from sklearn.base import clone
def table(a,name):
    df=pd.DataFrame(a);df.to_csv(G/(name+'.csv'),index=False);return df
cls=['Ia','II','Ibc']
def data():
    h,y,m,r=load();q=m['guard'];ok=q[:,3]>=0
    a=np.load(C/'replay_inputs.npz')
    assert np.array_equal(a['ids'][:len(h)],h.index)
    x=a['x'][list(a['modes']).index('guard'),:len(h)][ok]
    assert x.shape==(1464,121) and not np.isinf(x).any()
    return h[ok],y[ok],x,q[ok],r['guard'].loc[h.index[ok]]
def rotations(h):
    ids=np.load(root/'v101_102e/results/repair_oof.npz')['ids']
    for k in range(5):
        a=np.load(root/f'v102s/results/rotations/rot{k:02}.npz')
        tr,ca,th,te=[np.flatnonzero(h.index.isin(ids[a[key]])) for key in ['tr','ca','th','ix']]
        assert np.array_equal(te,np.flatnonzero(h.fold.values==k))
        v=np.r_[tr,ca,th,te];assert len(v)==len(set(v))
        yield k,tr,ca,th,te
def cal(p,y,ca):
    z=np.log(p.clip(1e-9))
    def loss(t):return -np.log(softmax(z[ca]*t,axis=1)[np.arange(len(ca)),y[ca]]).mean()
    t=minimize_scalar(loss,method='bounded',bounds=(.2,2.5)).x
    return softmax(z*t,axis=1)
def choose(s,y,th):
    # Strict empirical <=2 percent FPR on the separate cutoff set, never test labels.
    neg=np.sort(s[th[y[th]!=2]])[::-1]
    return np.nextafter(neg[int(.02*len(neg))],np.inf)
def report_metrics(y,p):
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1.) and p.min()>=0
    d=p.argmax(1);t=y==2;z=p[:,2]
    row=dict(AP=ap(t,z),low=low(t,z),auc=auc(t,z),loss=log_loss(y,p),macro_argmax=f1_score(y,d,average='macro'))
    row['catch50']=int(t[np.argsort(-z)[:50]].sum())
    for i,c in enumerate(cls):
        a=y==i
        row['ap_'+c]=ap(a,p[:,i]);row['rec_'+c]=np.mean(d[a]==i)
        row['loss_'+c]=-np.log(np.maximum(p[a,i],1e-12)).mean()
        row['mean_'+c]=p[:,i].mean()
        row['brier_'+c]=np.mean((p[:,i]-a)**2)
        if i!=2:
            ix=(a|t);score=z[ix]/np.maximum(z[ix]+p[ix,i],1e-15)
            row[c+'_Ibc']=auc(t[ix],score);row['low_vs_'+c]=low(t[ix],score)
    row['balanced_loss']=np.mean([row['loss_'+k] for k in cls])
    return row
class Record:
    def __init__(self,h,y):
        self.h=h;self.y=y;self.out={};self.cut={};self.trace=[]
    def add(self,name,p,th,te):
        if name not in self.out:
            self.out[name]=np.full((len(self.y),3),np.nan)
            self.cut[name]=np.zeros(len(self.y),bool)
        assert not np.isfinite(self.out[name][te]).any()
        self.out[name][te]=p[te]
        cutoff=choose(p[:,2],self.y,th)
        self.cut[name][te]=p[te,2]>=cutoff
        self.trace.append(dict(model=name,fold=self.h.fold.iloc[te[0]],threshold=cutoff,negatives=sum(self.y[th]!=2)))
    def save(self,tag):
        rows=[];t=self.y==2
        for key,p in self.out.items():
            m=report_metrics(self.y,p);q=self.cut[key]
            d=np.where(q,2,(p[:,1]>p[:,0]).astype(int))
            m.update(transfer_TP=sum(q&t),transfer_FP=sum(q&~t),transfer_FPR=np.mean(q[~t]),transfer_precision=t[q].mean() if q.any() else np.nan,transfer_macro=f1_score(self.y,d,average='macro'))
            rows.append(dict(model=key,**m))
        a=table(rows,tag);table(self.trace,tag+'_cutoffs')
        np.savez_compressed(G/(tag+'.npz'),ids=np.array(self.h.index,str),y=self.y,**self.out)
        np.savez_compressed(G/(tag+'_decisions.npz'),**self.cut)
        print(a[['model','AP','low','loss','Ia_Ibc','II_Ibc','transfer_TP','transfer_FP','transfer_macro']].round(4).to_string(index=False),flush=True)
def forest(k):
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=735+k,n_jobs=1))
def frozen(x,k):
    md=joblib.load(root/f'v104c/results/models/fit{k:02}.joblib')['models'][0]
    a=np.load(root/f'v104c/results/forecasts/fold{k:02}.npz')
    coef=a['terms'][list(a['keys']).index('conditional'),0,:,0]
    def pred(x,raw=False):
        f=md['flat'].predict_proba(x);b=md['cond'].predict_proba(x)[:,1]
        v=np.c_[(1-f[:,1])*(1-b),f[:,1],(1-f[:,1])*b]
        if raw:return v
        p=expit(logit((v[:,1]+v[:,2]).clip(1e-12,1-1e-12))*coef[0])
        q=expit(logit((v[:,2]/(v[:,1]+v[:,2])).clip(1e-12,1-1e-12))*coef[1])
        return np.c_[1-p,p*(1-q),p*q]
    return pred,md
def groupings():
    return dict(band_shape=[i for i in range(46) if i%23 not in (0,1,7,8)],brightness=[0,1,23,24],
        support=[7,8,30,31,*range(60,68),119,120],interpolated_color=list(range(46,60)),
        fit_shape=list(range(68,76)),fit_color=list(range(76,79)),fit_uncertainty=list(range(79,94)),
        measured_color=list(range(94,102)),anchored_color=list(range(102,119)))
groups=groupings()
assert sorted(sum(groups.values(),[]))==list(range(121))
colors=sum([v for key,v in groups.items() if 'color' in key],[])
