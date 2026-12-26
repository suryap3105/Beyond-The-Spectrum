"""Re-fit on public folds and the historical V9.9.1 roles, never the later reserve."""
from common import OUT, stats, np, pd
from learn import comparisons, boost
from hashlib import md5
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score, confusion_matrix
from joblib import Parallel,delayed

ROOT=OUT.parent/'v10'
CL=['Ia','II','Ibc']


def published(z):
    f=OUT/('probs_z_concat.csv' if z else 'probs_concat.csv')
    assert md5(f.read_bytes()).hexdigest()==('675d031c6028742975c0160ee2c99769' if z else '8848d8b8e2fc82f2b55643d775ff7e3b')
    d=pd.read_csv(f,index_col='Name')
    cols=['pSNIa','pSNII','pSNIIn','pSLSNI','pSNIbc']
    assert d.index.is_unique and np.allclose(d[cols].sum(axis=1),1)
    print('Published',z,len(d),confusion_matrix(d.Label,d[cols].values.argmax(axis=1)),flush=True)
    return d


def load():
    d=pd.read_csv(ROOT/'features/cohort.csv',index_col='object_id')
    a=np.load(ROOT/'features/physical.npz')
    assert d.index.is_unique and (a['ids']==d.index).all()
    d['row']=np.arange(len(d))
    d=d[d.eligible & d.ok_gr].copy()
    assert d.parent.is_unique and not (d.protected|d.overlaps_later|d.ambiguous).any()
    assert d['sample'].ne('future').all()
    d['y']=(d.truth=='Ibc').astype(int)
    d['year']=2000+d.index.str[3:5].astype(int)
    return d,{k:a[k] for k in ['gr','z','post','host']}


def fit(m,features,tr,te,full):
    assert not tr.index.intersection(te.index).size and not tr.parent.isin(te.parent).any()
    y=tr.truth.map(CL.index).values
    s=te[['year','y','truth','parent','Fold']].copy()
    a=np.column_stack([features[k] for k in m])
    x,t=a[tr.row],a[te.row]
    with threadpool_limits(limits=1):
        pred=comparisons(x,y,t)
        for name,p in pred.items():
            s[name]=p[:,2]
            s[name+'_class']=p.argmax(1)
        if full:
            # Class-equalized control. Keep raw argmax and natural probabilities distinct.
            w=1/np.bincount(y)[y].astype(float)
            p=boost().fit(x,y,sample_weight=w/w.mean()).predict_proba(t)
            s['balanced']=p[:,2]
            s['balanced_class']=p.argmax(1)
            p=p*np.bincount(y)
            p/=p.sum(axis=1,keepdims=True)
            s['restored']=p[:,2]
            s['restored_class']=p.argmax(1)
            for name,keys in [('post',['post']),('gr',['gr']),('host',m+['host'])]:
                u=np.column_stack([features[k] for k in keys])
                p=boost().fit(u[tr.row],y).predict_proba(u[te.row])
                s[name]=p[:,2]
                s[name+'_class']=p.argmax(1)
    return s


def summarize(tag,d):
    assert d.index.is_unique and d.parent.is_unique
    out=[]
    for key in [c[:-6] for c in d if c.endswith('_class')]:
        dec=d[key+'_class']
        pos=(dec==2)
        hit=int(d.y@pos)
        row=stats(d.y,d.year,d[key])
        # these are actual decisions, distinct from the fixed .5 columns
        row.update(panel=tag,arm=key,callTP=hit,callFP=pos.sum()-hit,
                   callF1=2*hit/(pos.sum()+d.y.sum()),macro3=f1_score(d.truth.map(CL.index),dec,average='macro')
                   if key!='Superphot' else np.nan)
        out.append(row)
    frame=pd.DataFrame(out)
    print(tag,frame[['arm','N','positives','AP','Brier','R02','callTP','callFP','callF1','macro3']].round(4).to_string(index=False),flush=True)
    d.to_csv(OUT/(tag+'.csv'),index_label='oid')
    return frame


def run():
    d,bank=load()
    scores=[]
    for z in [False,True]:
        ref=published(z)
        q=d.join(ref,how='inner')
        assert (q.y==q.Label.eq(4)).all()
        assert (q.truth==q.Label.map({0:'Ia',1:'II',2:'II',4:'Ibc'})).all()
        m=['gr','post']+(['z'] if z else [])
        parts=Parallel(n_jobs=4)(delayed(fit)(m,bank,q[q.Fold!=k],q[q.Fold==k],True) for k in range(10))
        out=pd.concat(parts).loc[q.index]
        out['Superphot']=q.pSNIbc
        winner=q[['pSNIa','pSNII','pSNIIn','pSLSNI','pSNIbc']].values.argmax(axis=1)
        out['Superphot_class']=np.where(winner==4,2,np.where(winner==0,0,1))
        scores.append(summarize('folds_z' if z else 'folds_noz',out))
    roles=pd.read_csv(ROOT/'inputs/roles.csv.gz')
    parts=[]
    for k in range(4,8):
        r=roles[roles.fold==k]
        a=r.loc[r.role=='train','object_id']
        b=r.loc[r.role=='test','object_id']
        tr=d.loc[d.index.intersection(a)]
        te=d.loc[b].assign(Fold=k)
        assert tr.available_mjd.max()<=te.available_mjd.min()
        print('Historical fold',k,len(tr),len(a),len(b),flush=True)
        parts.append(fit(['gr','post','z'],bank,tr,te,True))
    out=pd.concat(parts)
    # Read only the initial historical blocks from the archived control file.
    old=pd.read_csv(ROOT/'benchmark/controls.csv.gz',nrows=2002)
    assert set(old.fold)=={4,5,6,7}
    for name,sub in old.groupby('arm'):
        q=sub.set_index('object_id').loc[out.index]
        assert q.parent.equals(out.parent) and q.truth.equals(out.truth) and (q.fold==out.Fold).all()
        out[name]=q.Ibc
        out[name+'_class']=q.decision.map(CL.index)
    scores.append(summarize('chronological',out))
    pd.concat(scores).to_csv(OUT/'phase_metrics.csv',index=False)


if __name__=='__main__':
    run()
