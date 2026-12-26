"""All inference from archived predictions. These labels never feed the fit or policy."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sample import Q,K,PLAN,roles
from policies import read
from report import histories,aligned
from scores import evaluate


def cohorts(ids,y):
    _,miss,stable,_,_ = histories(ids,y)
    old = aligned(Q/'results/predictions.npz',ids)['H__quantum'][:,3]==2
    late = aligned(K/'follow.npz',ids)['compact_all90'][:,3]==2
    queue = pd.read_csv(Q/'results/review_queues.csv').query("method=='alternating' and policy=='equal42'")
    referred = np.isin(ids,queue.oid)
    target = miss & ~(old|late|referred)
    m = pd.read_csv(Q/'results/recovery_map.csv')
    assert set(ids[target])==set(m.loc[~m.quantum_frozen & ~m.review_alternating42 &
                                      (m.compact_all90_call!=2),'oid'])
    assert (target.sum(),(target&stable).sum(),sum(miss&(old|late)),sum(miss&referred),
            sum(miss&referred&(old|late)))==(52,38,7,12,2)
    return miss,stable,target


def summary(out):
    h,Y,sp,dense,ids,m = read(out)
    p,y = h[sp],Y[sp]
    pos = y==2
    miss,stable,target = cohorts(ids,y)
    ref = m['H'][:,3]==2
    assert np.array_equal(ref,aligned(K/'pred.npz',ids)['H'][:,3]==2)
    calls = aligned(out/'decisions.npz',ids)
    queues = aligned(out/'queues.npz',ids)
    rows,metrics,review,changes,byfold = [],[],[],[],[]
    for key,v in m.items():
        for j,rule in enumerate(('frozen','fpr','joint')):
            both = dense.copy()
            both[sp] = v[:,[0,1,2,3+j]]
            for pop,lab,pred in [('sparse',y,both[sp]),('combined',Y,both)]:
                metrics.append(dict(model=key,rule=rule,population=pop,**evaluate(lab,pred)))
    def stats(r):
        return dict(tp=sum(r&pos),fp=sum(r&~pos),ia=sum(r&(y==0)),ii=sum(r&(y==1)),
             new_tp=sum(r&pos&~ref),lost_tp=sum(ref&pos&~r),new_fp=sum(r&~pos&~ref),
             removed_fp=sum(ref&~pos&~r),miss69=sum(r&miss),target52=sum(r&target),
             stable38=sum(r&target&stable),targets=' '.join(p.parent[r&target]))
    for name in calls.files[1:]:
        r = calls[name]
        model,rule = name.split('__')
        if rule in ('add','both','confirm','reverse','sed'):
            assert np.all(r[ref])
        s = stats(r)
        rows.append(dict(model=model,rule=rule,**s,net_ok=s['fp']<=12,
                      identity_ok=s['new_fp']==0,kept_H_tp=s['lost_tp']==0))
        for k in range(5):
            f = p.fold.values==k
            byfold.append(dict(model=model,rule=rule,fold=k,tp=sum(r&pos&f),fp=sum(r&~pos&f),
               lost_tp=sum(ref&pos&~r&f),new_fp=sum(~ref&~pos&r&f),target52=sum(r&target&f)))
        for i in np.flatnonzero(r!=ref):
            changes.append(dict(model=model,rule=rule,oid=ids[i],parent=p.parent.iat[i],
                subtype=p.subtype.iat[i],action='add' if r[i] else 'remove',ibc=pos[i],target=target[i]))
    for name in queues.files[1:]:
        r = queues[name]>0
        assert not (r&ref).any()
        review.append(dict(policy=name,n=r.sum(),ibc=sum(r&pos),other=sum(r&~pos),
                      target52=sum(r&target),stable38=sum(r&target&stable),targets=' '.join(p.parent[r&target])))
    for key,res in [('metrics',metrics),('automatic',rows),('changes',changes),('byfold',byfold),('review',review)]:
        pd.DataFrame(res).to_csv(out/(key+'.csv'),index=False)
    case = pd.read_csv(Q/'results/events.csv',index_col='oid').loc[ids]
    case = case[['parent','group','subtype','source','fold','decision','p_Ia','p_II','p_Ibc','cut',
                 'p_cc','p_within','gap_to_cut','barrier','H_rank','H_false_at_score',
                 'L_Ia_calls','L_II_calls','L_unscored','L_best_p','L_best_arm','host_live','observation_test',
                 'bands','n','n_det','span','snr','npair','c0','e0','dc','err_dc','phase_sd','measured_rate']].copy()
    case['target'] = target
    assert np.array_equal(case.decision,m['H'][:,3])
    visit = pd.read_csv(out/'visits.csv')
    x = pd.read_csv(out/'features.csv')
    costs,calibrate,heads = [],[],[]
    parts = [("all",np.ones(len(ids),bool)),("52",target),("38",target&stable),
             ("14",target&~stable),("H_hits",ref&pos),("negative",~pos)]
    for arm in PLAN['arms']:
        a = visit[visit.arm==arm].set_index('oid').loc[ids]
        z = x[x.arm==arm].set_index('oid').loc[ids]
        assert np.array_equal(z.usable,a.usable)
        for col in ('attempts','measured','failed','elapsed','usable'):
            case[arm+'_'+col] = a[col]
        for col in ('precise','rate','sed_ia','sed_ii','sed_rest'):
            case[arm+'_'+col] = z[col]
        for g,b in parts:
            costs.append(dict(arm=arm,group=g,n=sum(b),attempts=a.attempts[b].sum(),
                measured=a.measured[b].sum(),failed=a.failed[b].sum(),elapsed=a.elapsed[b].median(),
                unknown=a.unknown_sec[b].sum(),known_seconds=a.known_sec[b].sum(),usable=a.usable[b].sum(),
                pair=(z.precise[b]>0).sum(),rate=z.rate[b].sum(),favors_both=(z.sed_rest[b]>0).sum()))
    case = case.copy()
    for model in ['H','expanded','shape_H','shape_pair4','shape_decline','hybrid_all30','hybrid_all90','shape_all90','q_ring']:
        v = m[model]
        score = v[:,2]
        case[model+'_P'] = score
        case[model+'_rank'] = pd.Series(score).rank(ascending=False,method='max').values
        case[model+'_fp_at_score'] = [sum((score>=q)&~pos) if np.isfinite(q) else np.nan for q in score]
        for group,b in [('one_band',case.bands==1),('no_rate',case.H_rate==0),('rate',case.H_rate==1),
                        ('no_pair',case.H_precise==0),('pair',case.H_precise>0)]:
            idx = np.asarray(b)&np.isfinite(score)
            if idx.sum():
                calibrate.append(dict(model=model,group=group,scored=sum(idx),ibc=sum(pos[idx]),
                    actual=pos[idx].mean(),pred=score[idx].mean(),brier=np.mean((score[idx]-pos[idx])**2)))
        if model in ('expanded','hybrid_all90'):
            for j,name in enumerate(('CC','Ibc_over_II','direct','weakest','keep_or_add','above_limit')):
                case[model+'_'+name] = v[:,6+j]
            case[model+'_weak'] = np.where(v[:,3]<0,'unscored',np.array(['CC','Ibc_over_II','direct'])[v[:,6:9].argmin(1)])
            for group,b in parts:
                for j,key in enumerate(('CC','Ibc_over_II','direct')):
                    exist = b & np.isfinite(v[:,6+j])
                    heads.append(dict(model=model,group=group,score=key,n=exist.sum(),
                            median_z=np.median(v[exist,6+j]),above_mean=sum(v[exist,6+j]>0)))
    for key in queues.files[1:]:
        case['review_'+key] = queues[key]
    decisions = {name:calls[name] for name in calls.files[1:]}
    case['automatic_rules'] = [' '.join(name for name in decisions if decisions[name][i])
                               for i in range(len(case))]
    case['net_ok_rules'] = [' '.join(r['model']+'__'+r['rule'] for r in rows if r['net_ok'] and
                            decisions[r['model']+'__'+r['rule']][i]) for i in range(len(case))]
    case.index.name = 'oid'
    case.to_csv(out/'events.csv')
    case[target].sort_values(['group','parent']).to_csv(out/'remaining52.csv')
    pd.DataFrame(costs).to_csv(out/'observations.csv',index=False)
    pd.DataFrame(calibrate).to_csv(out/'calibration.csv',index=False)
    pd.DataFrame(heads).to_csv(out/'head_diagnostics.csv',index=False)


if __name__=='__main__':
    from sample import D
    summary(D/'results')
