"""Compare matched models and specialist uncertainty on paired events."""
import pandas as pd
import numpy as np
from extend_policy import OUT,ARMS,read,model,load_test
from uncertainty import paired
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

def compare():
    d,r=read()
    metrics=pd.concat([pd.read_csv(OUT/f'{tag}_scores.csv') for tag in ARMS],ignore_index=True)
    metrics.to_csv(OUT/'specialists.csv',index=False)
    print(metrics[metrics.group.eq('all')].pivot(index='arm',columns='task',values='auc').round(4))
    a=load_test('fixed',d.index)
    b=load_test('free',d.index)
    left,_,prior=model('fixed')
    right,_,base=model('free')
    assert left.names==right.names and np.allclose(prior,base)
    for key in left.blocks:
        for l,rgt in zip(left.blocks[key],right.blocks[key]):
            assert str(l.get_params())==str(rgt.get_params())
    d['fixed']=a.p
    d['free']=b.p
    dif=paired(d,d.year.values,'new_heads','free',['fixed'])
    rng=np.random.default_rng(375)
    for k in ['IIb','Ia']:
        pos=d.index[d.species.eq(k)]
        neg=d.index[d.y.eq(1)]
        # Pairwise AUC contributions allow stratified paired resampling without refitting.
        def matrix(q):
            v=q.loc[pos,k].values[:,None]-q.loc[neg,k].values
            return (v>0)+.5*(v==0)
        for ref in ['old_pool','no_ia' if k=='Ia' else 'no_lines','no_aug','no_flux']:
            delta=matrix(a)-matrix(load_test(ref,d.index))
            vals=[]
            for _ in range(40):
                w=rng.multinomial(len(pos),np.full(len(pos),1/len(pos)),size=100)
                z=rng.multinomial(len(neg),np.full(len(neg),1/len(neg)),size=100)
                vals.extend(np.sum((w@delta)*z,axis=1)/(len(pos)*len(neg)))
            lo,hi=np.quantile(vals,[.025,.975])
            dif.append(dict(panel=k,ref=ref,arm='fixed',metric='AUC',change=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(dif).to_csv(OUT/'paired.csv',index=False)
    print(pd.DataFrame(dif).round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):compare()

