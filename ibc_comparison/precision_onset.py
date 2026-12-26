"""Paired synthetic test of delayed coverage for otherwise identical shock signals."""
from fit_validation import simulate,solve,NAMES,MODELS,DEST,COUNTS
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

def classify(a,z):
    losses=[]
    for j in range(4):
        score=solve(j,z,a,refine=True)[1]
        losses.append(score+(len(NAMES[j])+int(j==0))*np.log(len(a)))
    return MODELS[np.argmin(losses)]

def run():
    # Remove visits in the first five observed days, re-zero the first retained detection.
    # The random deletion control keeps the same number of points, including the trigger.
    rows=[]
    for i in range(512):
        k=(i//2)%4
        if k not in [1,3]:
            continue
        n=COUNTS[i%2]
        rng=np.random.default_rng(58001+i)
        a,z,_,_=simulate(k,n,rng)
        delayed=a[a[:,0]>=5].copy()
        assert len(delayed)>=5
        indices=np.r_[0,np.sort(rng.choice(np.arange(1,len(a)),len(delayed)-1,replace=False))]
        for key,v in [('complete',a),('random',a[indices]),('delayed',delayed)]:
            v=v.copy()
            offset=v[0,0]
            v[:,0]-=offset
            best=classify(v,z)
            rows.append(dict(parent=i,model=MODELS[k],source_n=n,view=key,n=len(v),delay=offset,choice=best,
                             right=best==MODELS[k],shock=best=='cool',arnett=best=='arn'))
    f=pd.DataFrame(rows)
    ref=pd.read_csv(DEST/'refined_parameters.csv.gz',low_memory=False)
    q=ref[(ref.source=='sim')&(ref.zmode=='fixed')&(ref.parameter=='epoch')].copy()
    q.index=q.parent.astype(int)
    full=f[f.view=='complete']
    assert np.array_equal(full.choice.values,q.loc[full.parent].preferred)
    f.to_csv(DEST/'onset.csv',index=False)
    g=f.groupby(['model','source_n','view']).agg(N=('parent','size'),median_n=('n','median'),delay=('delay','median'),
                     true_family=('right','mean'),shock=('shock','mean'),arnett=('arnett','mean'))
    g.to_csv(DEST/'onset_summary.csv')
    print(g.round(4).to_string())

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
