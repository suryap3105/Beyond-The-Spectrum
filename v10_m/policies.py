"""Lock the automatic and review decisions before computing error strata."""
import numpy as np
import pandas as pd
from scipy.special import entr
from sample import PLAN,roster


def read(out):
    h,Y,sp,dense = roster()
    ids = h.index[sp].to_numpy(str)
    models = {}
    for filename in ['classical','quantum']:
        z = np.load(out/(filename+'.npz'))
        assert np.array_equal(ids,z['ids'])
        models.update({key:z[key] for key in z.files if key!='ids'})
    return h,Y,sp,dense,ids,models


def decide(out):
    h,_,sp,_,ids,m = read(out)
    fold = h.fold.to_numpy()[sp]
    H = m['H']
    alert = H[:,3]==2
    uncalled = ~alert & (H[:,3]>=0)
    caps = np.bincount(fold[alert],minlength=5)
    calls, queues = {}, {}
    def rank(score,eligible,quota):
        select = np.zeros(len(ids),int)
        for k,n in enumerate(quota):
            idx = np.flatnonzero((fold==k)&eligible&np.isfinite(score))
            ranked = idx[np.lexsort((ids[idx],-score[idx]))[:n]]
            select[ranked] = np.arange(1,len(ranked)+1)
        return select
    for name,v in m.items():
        for j,rule in enumerate(['frozen','fpr','joint']):
            calls[name+'__'+rule] = v[:,3+j]==2
        if name not in ('H','control_all30','control_all90'):
            calls[name+'__add'] = v[:,10]==1
        for key,quota in [('historical',caps),('10',[2]*5),('15',[3]*5),('20',[4]*5)]:
            calls[name+'__'+key] = rank(v[:,2],v[:,3]>=0,quota)>0
    # Sensitivity checks for corroboration by two different evidence sources.
    for tag,first,second in [('early_physics','expanded','template_H'),
                              ('late_physics','hybrid_all90','template_all90'),
                              ('early_late','expanded','hybrid_all90')]:
        calls[tag+'__both'] = (m[first][:,10]==1)&(m[second][:,10]==1)
    for key,count in [('42',[8,8,10,8,8]),('100',[20]*5)]:
        for name,score in dict(H=H[:,2],entropy=entr(H[:,:3]).sum(1),
                               direct=m['expanded'][:,8],consensus=m['expanded'][:,9],
                               hybrid=m['expanded'][:,2],ring=m['q_ring'][:,2],
                               late=m['hybrid_all90'][:,2],late_shape=m['shape_all90'][:,8]).items():
            eligible = ~alert if name.startswith('late') else uncalled
            queues[name+'__'+key] = rank(score,eligible,count)
        # Independent direct head vs H rejection. A large disagreement warrants a spectrum.
        score = m['expanded'][:,8]-np.log(H[:,2].clip(1.e-4,1)/.05)*.5
        queues['disagree__'+key] = rank(score,uncalled,count)
        # Request new data only for prioritized candidates. Extend H with subsequent direct visits.
        queues['follow__'+key] = rank(m['expanded'][:,8]+entr(H[:,:3]).sum(1),uncalled,count)
    np.savez_compressed(out/'decisions.npz',ids=ids,**calls)
    np.savez_compressed(out/'queues.npz',ids=ids,**queues)
