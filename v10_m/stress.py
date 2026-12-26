"""Exploratory sensitivity, not independent replication. No threshold search."""
import numpy as np
import pandas as pd
from sample import PLAN,K,J,roles
from policies import read
from learn import classifier


def stress(out):
    h,Y,sp,_,ids,m = read(out)
    p,y = h[sp],Y[sp]
    g = pd.read_csv(out/'constrained.csv').query("arm=='all90'").set_index('oid').loc[h.index]
    assert g.usable[sp].all()
    x = g.drop(columns=['arm','usable']).fillna(-999).to_numpy(float)
    vi = pd.read_csv(K/'visits.csv').query("arm=='H'").set_index('oid').loc[ids].idx
    arms = np.load(out/'constrained.npz')
    assert np.array_equal(ids,arms['ids'])
    scores = [arms['bound_all90'][:,1].astype(bool)]
    for r in (1,2,3,4):
        vote = np.zeros(len(ids),bool)
        for k in range(5):
            tr,cal,th,test = roles(k,h)
            ca,th0,te = (np.flatnonzero(p.index.isin(h.index[u])) for u in (cal,th,test))
            a = np.load(K/'scores.npz')['p'+str(k)][vi,2]>=np.load(J/'frozen.npz')['cut'+str(k)]
            pool = np.r_[ca,th0]
            neg = pool[(y[pool]!=2)&~a[pool]]
            s = classifier(x[tr],Y[tr],x[sp],PLAN['seed']+19*k+100*r)
            score = ((s-s[ca].mean(0))/np.maximum(s[ca].std(0),.05)).min(1)
            vote[te] = score[te]>score[neg].max()
        scores.append(vote)
        print('Seed sensitivity',r,flush=True)
    votes = np.array(scores)
    np.savez_compressed(out/'stress.npz',ids=ids,exceeds=votes)
    event = pd.read_csv(out/'events.csv',index_col='oid').loc[ids]
    target = event.target.values
    H = m['H'][:,3]==2
    rows = []
    for key,v in [*[(f'seed{r}',a) for r,a in enumerate(scores)],('majority',votes.sum(0)>=3),
                  ('unanimous',votes.all(0))]:
        add = v & ~H
        rows.append(dict(key=key,tp=sum((v|H)&(y==2)),fp=sum((v|H)&(y!=2)),new_tp=sum(add&(y==2)),
              new_fp=sum(add&(y!=2)),target=sum(add&target),names=' '.join(p.parent[add&target]),
              additions=' '.join(p.parent[add])))
    pd.DataFrame(rows).to_csv(out/'stress.csv',index=False)
    # Union counts undo the false impression that H and the day-90 replay are free to combine.
    visits = pd.read_csv(out/'visits.csv')
    s = {a:v.set_index('oid').loc[ids] for a,v in visits.groupby('arm')}
    overlaps = []
    for a,b in zip(s['H'].selected,s['all90'].selected):
        ah,al = set(a.split()),set(b.split())
        assert ah<=al
        overlaps.append(len(al-ah))
    assert np.array_equal(overlaps,(s['all90'].attempts-s['H'].attempts).values)
    event['bound90_votes'] = votes.sum(0)
    event['bound90_new'] = scores[0]&~H
    event['extra_attempts_90'] = overlaps
    event.to_csv(out/'events.csv')
    event[target].sort_values(['group','parent']).to_csv(out/'remaining52.csv')


if __name__=='__main__':
    from sample import D
    stress(D/'results')
