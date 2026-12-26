"""Reproduce chronological survey, thinning, horizon and transfer tests with the pivot."""
from pivot_model import *
from common import OUT,OA,stats
from survey import meta
from joblib import Parallel,delayed
from sklearn.metrics import f1_score

def frame(day,kind='base'):
    return pd.read_parquet(CACHE/f'{day}_{kind}.parquet')


def run(survey,day,early=None):
    trainmeta=pd.read_csv(OA/'results/parents.csv',index_col='parent')
    if early:
        f=pd.read_csv(OA/'models/research_v2/folds.csv')
        f=f[(f.fold==f'{survey}_{early}')&(f.survey==survey)]
        tr=trainmeta.loc[f.loc[f.role=='train','parent']]
        te=trainmeta.loc[f.loc[f.role=='assessment','parent']]
    else:
        tr=trainmeta.query("survey==@survey & status=='train'")
        te=trainmeta.query("status=='later'")
    assert tr.index.intersection(te.index).empty and tr.start.max()+90<te.start.min()
    base=frame(day)
    test=base.loc[te.index]
    views={'base':test}
    if day in [30,60,90] and not early:
        views['thin']=frame(day,'thin').loc[te.index]
        if day==90:
            views['half']=frame(day,'half').loc[te.index]
    scores={name:te[['survey','label','family','year','n']].copy() for name in views}
    aug=[base.loc[tr.index]]
    if day in [30,90] and not early:
        aug+=[frame(day,k).loc[tr.index] for k in ['aug1','aug2']]
    with threadpool_limits(limits=1):
        models=[train(aug,tr,z) for z in [False,True]]
        if not early:
            joblib.dump(models,CACHE/f'{survey}_{day}.joblib',compress=3)
        for view,g in views.items():
            d=scores[view]
            d['origin']=survey
            d['y']=d.family.eq('Ibc').astype(int)
            d['has_z']=g.known_salt_z.notna()
            d['n_seen']=g.obs_n
            d['view']=view
            for mode,res in [('blind',models[0].predict(g)),('routed',route(models,g))]:
                for name,p in res.items():
                    assert np.allclose(p.sum(1),1.)
                    tag=mode+'_'+name
                    d[tag]=p[:,2]
                    d[tag+'_class']=p.argmax(1)
                    if name in ('guard','blend','pair'):
                        d[tag+'_Ia']=p[:,0]
                        d[tag+'_II']=p[:,1]
            d['split']=early or 2021
            d['day']=day
        if not early and day in [30,90]:
            for arm in ['dual','three','physics','empirical','all']:
                for mode,z in [('blind',False),('routed',True)]:
                    branch=train(aug[:1],tr,z,(19,),arm)
                    if not z:
                        branch0=branch
                        res=branch.predict(test)
                    else:
                        res=route([branch0,branch],test)
                    scores['base'][mode+'_ablate_'+arm]=res['blend'][:,2]
    fname=f'{survey}_{day}'+('_'+str(early) if early else '')
    out=pd.concat(scores.values())
    out.to_parquet(CACHE/(fname+'.parquet'))
    d=scores['base'].query('survey==origin')
    print(fname,len(tr),len(d),[(a,round(stats(d.y,d.year,d[a])['AP'],4),stats(d.y,d.year,d[a])['hits'])
          for a in ['blind_blend','blind_guard','routed_blend','routed_guard']],flush=True)


if __name__=='__main__':
    import sys
    days=[int(k) for k in sys.argv[1:]] or [30,90,60,14]
    jobs=[(s,k,None) for k in days for s in ['ZTF','ATLAS']]
    if 90 in days:
        jobs.extend((s,90,k) for s in ['ZTF','ATLAS'] for k in [2019,2020])
    Parallel(n_jobs=3)(delayed(run)(*job) for job in jobs)
