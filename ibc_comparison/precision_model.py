"""Fixed ZTF alternatives. No ID, subtype, confidence of source label or calendar input."""
from precision_metrics import *
from precision_pair import paired_input
from precision_data import bank,threadpool_limits
from survey import CL
from pivot_model import Branch
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import logit,expit
import joblib

def datasets(tag='base',refined=False):
    p=cohort()
    if tag=='thin':
        p=p.query("status=='later'")
    if tag=='extra':
        x=pd.read_parquet(CACHE/'extra_90.parquet')
        p=pd.read_csv(CACHE/'extra.csv',index_col='object_id')
        p['catalog']=p.z
        p['status']='extra'
        p['y']=p.family.eq('Ibc').astype(int)
        t=[pd.read_parquet(CACHE/f'extra_{j}.parquet') for j in [30,60]]
    else:
        x=bank(p.index,tag=tag)
        t=[bank(p.index,j,tag) for j in [30,60]]
    if refined:
        q=pd.read_parquet(DEST/f'refined_{tag}.parquet').loc[x.index]
        assert len(q)==len(x)
        x[q.columns]=q
    sed=pd.read_parquet(DEST/f'sed_{tag}.parquet')
    host=pd.read_parquet(DEST/'host.parquet').reindex(p.index)
    assert x.index.equals(p.index) and sed.index.equals(p.index)
    return p,x,t,sed,host


def vector(x,t,sed,host,mode,block):
    # One-band batches can omit an entire set of shape features.
    required=['shape_1_4','shape_1_2','shape_colour5','shape_colour2','shape_0_time','shape_1_time']
    x=x.reindex(columns=x.columns.union(required,sort=False))
    assisted=mode=='fixed'
    common=paired_input(x,assisted)
    phys=common.filter(regex='^free_').rename(columns=lambda s:s[5:])
    empirical=common.filter(regex='^(shape_|mag|obs_|peakmag)')
    # Same shape, apparent/standardized magnitudes, fitted duration and residual features either way.
    z=phys.salt_z
    extra={'peak_abs':x.peakmag-25-5*np.log10(4282.75*z*(1+.775*z)),
           'decline':x.shape_1_4/x.shape_1_2,'colour_change':x.shape_colour5-x.shape_colour2,
           'peak_gap':x.shape_0_time-x.shape_1_time,
           'dispersion':phys.salt_z-phys.arn_z}
    for b in [0,1]:
        for l,r in [(2,4),(3,5),(4,6),(2,6)]:
            v=x.get(f'shape_{b}_{r}',pd.Series(np.nan,index=x.index))
            u=x.get(f'shape_{b}_{l}',pd.Series(np.nan,index=x.index))
            extra[f'd{b}_{l}_{r}']=-2.5*np.log10(v/u)
    for j,y in zip([30,60],t):
        q=paired_input(y,assisted)
        for f in ['salt_colour','salt_standard','salt_x1','salt_loss','arn_loss','arn_fni','arn_td',
                  'plateau_loss','cool_loss','salt_arn_logratio','arn_plateau_logratio','cool_gain']:
            extra[f'{j}_{f}']=q['free_'+f]
            extra[f'{j}_delta_{f}']=q['free_'+f]-phys[f]
    extra=pd.DataFrame(extra,index=x.index)
    tmp=sed.filter(regex='^sed_' if assisted else '^blind_').copy()
    tmp.columns=[s.split('_',1)[1] for s in tmp]
    light=tmp.filter(regex='^(?!curve_)')
    # Pairwise empirical template preferences and independent radioactive/plateau fits.
    compact=phys.filter(regex='^salt_(x1|colour|standard|loss|mae|epoch)$|^arn_(v|mass|fni|td|loss|mae)$|^plateau_(fade|energy|loss)$|^cool_(gain|width|loss)$|_logratio$')
    shapes=empirical.filter(regex='^shape_(colour|[01]_(peak_width|rise|early|late|lag|slope|skew|start))|^mag|^peakmag')
    base=extra.filter(regex='^(peak_|d[01]|decline|colour)')
    blocks={'fits':[phys,empirical,extra],'sed':[tmp,shapes,base],'small':[compact,shapes,base,light],
            'joint':[phys,empirical,extra,light],'wide':[phys,empirical,extra,tmp,host],
            'full':[phys,empirical,extra,tmp]}
    q=pd.concat([v.add_prefix(f'aux_{i}_') for i,v in enumerate(blocks[block])],axis=1)
    assert q.columns.is_unique and not np.isinf(q.values).any()
    return q

class Model:
    def __init__(self,seeds=(19,41)):
        self.seeds=seeds

    def fit(self,q,l):
        y=l.family.map(CL.index).values
        self.m=Branch(False,self.seeds).fit(q,y,l.label.eq('SN IIb').values)
        return self

    def predict(self,q,prior):
        p=self.m.predict(q)
        out={}
        for tag,a in p.items():
            b=a*(prior/self.m.prior)
            out[tag]=b/b.sum(1,keepdims=True)
        return out


def evaluate_one(block,mode,refined=False):
    p,x,t,s,h=datasets(refined=refined)
    T=p.query("status=='train'")
    E=p.query("status=='later'")
    prior=T.family.value_counts(normalize=True).reindex(CL).values
    add,xx,tt,ss,hh=datasets('extra',refined)
    a=vector(x,t,s,h,mode,block)
    b=vector(xx,tt,ss,hh,mode,block)
    assert not len(T.index.intersection(E.index)) and not add.parent.isin(p.index).any()
    tr=a.loc[T.index]
    frames=[]
    for name,xt,lt in [('core',tr,T),('more',pd.concat([tr,b]),pd.concat([T,add]))]:
        if block=='wide' and name=='more':
            continue
        tag=f'{mode}_{block}_{name}'+('_ref' if refined else '')
        m=Model().fit(xt,lt)
        score=m.predict(a.loc[E.index],prior)
        d={}
        for k,r in score.items():
            d[tag+'_'+k]=r[:,2]
            d[tag+'_'+k+'_Ia']=r[:,0]
            d[tag+'_'+k+'_II']=r[:,1]
        frames.append(pd.DataFrame(d,index=E.index))
        joblib.dump(m,DEST/(tag+'.joblib'),compress=1)
    return pd.concat(frames,axis=1)

def summarize(pred,name):
    d=baseline()
    prior=cohort().query("status=='train'").family.value_counts(normalize=True).reindex(CL).values
    assert set(pred.index)==set(d.index)
    scores=pred.loc[d.index]
    rows=[]
    for a in scores:
        if a.endswith(('_Ia','_II')):
            continue
        m=metric(d,scores[a],a)
        q=scores[[a+'_Ia',a+'_II',a]].values
        np.testing.assert_allclose(q.sum(1),1.)
        m.update({'c_'+k:v for k,v in decision(d,cost_ratio(q,prior)>1).items()})
        rows.append(m)
    out=pd.DataFrame(rows)
    out.to_csv(DEST/(name+'_metrics.csv'),index=False)
    scores.to_parquet(DEST/(name+'.parquet'))
    print(out.sort_values('fp')[['arm','AP','Brier','fp','retained','tp20','tp49','c_tp','c_fp','c_retained']].head(24).round(4).to_string(index=False),flush=True)

def worker(job):
    with threadpool_limits(limits=1):
        q=evaluate_one(*job)
        print(job,'complete',flush=True)
        return q

if __name__=='__main__':
    import sys,precision_model
    from joblib import Parallel,delayed
    refined='--refine' in sys.argv
    jobs=[(block,mode,refined) for block in (['joint','small','fits'] if refined else ['small','joint','fits','sed','full','wide']) for mode in ['fixed','free']]
    result=Parallel(n_jobs=2)(delayed(precision_model.worker)(job) for job in jobs)
    summarize(pd.concat(result,axis=1),'polished' if refined else 'rankers')
