"""PHASE-ZTF V10.3C, sealed parent partitions and coverage reconstructed at the cutoff."""
from pathlib import Path
import numpy as np,pandas as pd,sys,joblib,json
P=Path(__file__).resolve().parent;ROOT=P.parent;PRE=ROOT/'v102c';D=PRE/'results'
R=P/'results';F=R/'predictions';L=R/'scores';M=R/'models'
sys.path.insert(0,str(PRE))
import train_c as E
from core_c import A,J,X,U,N,MAIN,C,B,T,V,splitcheck,score,metric,df,GATES,evaluate,records,ThreadPoolExecutor
from prepare_c import data
from train_p import infer
from shared import ranks
from scipy.special import expit,logit
VIEW=['gr','model_peak','gr_peak','observer','no_limits','direct_color','corrected','pair_corrected']
MAIN_V=['gr_peak','observer','pair_corrected']
CELLS=['unpaired','single_or_short','repeat_sparse','well']
def dump(t,key,index=False):
    t.to_csv(R/(key+'.csv'),index=index)
def init():
    global h,y,q,ids,a,cell,binary,features,ledger
    E.init();h=E.h;y=E.y;q=E.q;ids=E.ids
    _,a,obs,ebv=data()
    features=E.x
    z=dict(np.load(D/'features.npz'))
    assert np.array_equal(ids,z['ids'])
    features['model_peak']=np.column_stack([z['gr'],z['fit'][:,8]]).astype('f4')
    assert len(obs)==len(ids) and len(a)==794
    binary=np.array([V.qd(d) for d,l in obs],bool)
    assert np.array_equal(binary[:N],q) and np.array_equal(binary[N:],a['sparse'].eq(False).values)
    direct=np.isfinite(z['measured'][:,0]);rep=np.isfinite(z['measured'][:,4])
    cell=np.select([~direct,~binary&~rep,~binary&rep],[0,1,2],default=3).astype(int)
    ledger=pd.DataFrame(dict(object_id=ids,role=np.where(np.arange(len(ids))<N,'development','control'),well=binary,
                 pair=direct,repeat=rep,modeled_color=np.isfinite(z['fit'][:,8]),n_pairs=z['diagnostic'][:,-2],
                 nights=[len(np.unique(np.floor(d[:,0]))) for d,l in obs],span=[np.ptp(d[:,0]) for d,l in obs],cell=np.array(CELLS)[cell]))
    assert (ledger.pair==(ledger.n_pairs>=1)).all() and not np.any(rep&~direct)
def roles(rep):
    # Original rotation roles are immutable. New eligibility comes from previously unused development rows.
    if rep<32:
        tr,ca,th,ix=E.part(rep)
    else:
        k=(rep-32)%5
        field=rep<37
        block=h.field.iloc[:MAIN].values.astype(int)%5 if field else np.floor(h.ra.values/72).astype(int)
        group=(block-k)%5
        good=(np.arange(len(group))<MAIN)&(group==1)
        tr=np.flatnonzero(group>=2);ix=np.flatnonzero(group==0)
        ca=np.flatnonzero(good&h.calibration.values[:len(group)]);th=np.flatnonzero(good&~h.calibration.values[:len(group)])
    ca2,th2=ca.copy(),th.copy()
    if rep<30:
        k=rep%5
        extra=(h.fold.values==(k+4)%5)|((h.fold.values==(k+3)%5)&(np.arange(N)>=MAIN))
        rng=np.random.default_rng(103810+rep)
        def more(choose):
            j=np.flatnonzero(extra&choose)
            if rep<5:return j
            return np.sort(np.concatenate([rng.choice(j[u],len(u)) for u in h.iloc[j].groupby(['fold','quality','truth','origin']).indices.values()]))
        ca2=np.r_[ca,more(h.calibration.values)]
        th2=np.r_[th,more(~h.calibration.values)]
    for t,b in [(ca,th),(ca2,th2)]:
        splitcheck([tr,t,b,ix])
        assert max(np.r_[tr,t,b,ix])<N
    if rep<5:assert len(np.unique(np.r_[tr,ca2,th2,ix]))==N
    return dict(train=tr,cal=ca,cut=th,cal2=ca2,cut2=th2,test=ix)
def seed(rep):return 105061+rep if rep<5 else 109000+rep if rep<32 else 109031+(rep-32)%5
def group_masks():
    i=np.arange(N);c=cell[:N]
    return dict(combined=i>=0,sparse=~q,well=q,unpaired=c==0,short_paired=c==1,repeat_sparse=c==2,
                sparse_no_pair=(c==0)&~q,sparse_missing=~q&~ledger.modeled_color.values[:N],
                sparse_main=~q&(i<MAIN),sparse_added=~q&(i>=MAIN))
