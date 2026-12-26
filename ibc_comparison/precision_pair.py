"""A paired, same-support experiment. The only changed input is fitted vs catalogue redshift."""
from precision_metrics import *
from precision_data import bank,Parallel,delayed,threadpool_limits
from pivot_model import Branch
from uncertainty import paired
from survey import CL
import joblib

def paired_input(x,fixed):
    # Put *either* fitted block under the same names. No additional features in the assisted arm.
    empirical=x.filter(regex='^(shape_|obs_|mag|peakmag)').copy()
    free=x.filter(regex='^free_').rename(columns=lambda c:c[5:])
    known=x.filter(regex='^known_').rename(columns=lambda c:c[6:])
    physics=free.copy()
    if fixed and len(known.columns):
        ok=known.salt_z.notna()
        physics.loc[ok]=known.reindex(columns=free.columns).loc[ok]
    return pd.concat([empirical,physics.add_prefix('free_')],axis=1)

def run(panel):
    p=cohort()
    if panel!='all':
        p=p[p[panel].notna()]
    tr=p[p.status.eq('train')]
    te=p[p.status.eq('later')]
    assert tr.start.max()+90<te.start.min() and not set(tr.index)&set(te.index)
    d=baseline().loc[te.index].copy()
    x=bank(p.index,more=panel!='z')
    y=tr.family.map(CL.index).values
    b=tr.label.eq('SN IIb').values
    prior=np.bincount(y)/len(y)
    scores,rows,models=[],[],[]
    with threadpool_limits(limits=1):
        for mode in ['free','fixed']:
            u=paired_input(x,mode=='fixed')
            # Branch treats both blocks as the same design by construction.
            model=Branch(False).fit(u.loc[tr.index],y,b)
            models.append(model)
            q=model.predict(u.loc[te.index])['blend']
            if mode=='fixed' and panel=='all':
                q[te.catalog.isna()]=scores[0][te.catalog.isna()]
            scores.append(q)
            assert np.allclose(q.sum(1),1.)
            d[mode]=q[:,2]
            d[mode+'_Ia']=q[:,0]
            d[mode+'_II']=q[:,1]
            d[mode+'_ratio']=cost_ratio(q,prior)
            r=metric(d,q[:,2],mode)
            r.update(panel=panel,train=len(tr),**{'decision_'+k:v for k,v in decision(d,d[mode+'_ratio']>1).items()})
            rows.append(r)
        m,n=models
        assert m.cols==n.cols and len(m.cols)==len(set(m.cols)) and m.seeds==n.seeds
        assert m.et.get_params()==n.et.get_params() and np.array_equal(m.prior,n.prior)
        for (a,h),(b,j) in zip(m.boost,n.boost):
            for g,l in zip([a,*h],[b,*j]):
                assert g.get_params()==l.get_params()
        joblib.dump(models,DEST/f'pair_{panel}.joblib',compress=2)
        d.to_csv(DEST/f'pair_{panel}.csv')
        print(panel,len(tr),len(te),len(m.cols),flush=True)
        return rows,paired(d,d.year.values,panel,'free',['fixed'])

if __name__=='__main__':
    results=Parallel(n_jobs=2)(delayed(run)(panel) for panel in ['z','catalog','all'])
    for k,name in enumerate(['paired','paired_intervals']):
        d=pd.DataFrame(sum([r[k] for r in results],[]))
        d.to_csv(DEST/(name+'.csv'),index=False)
        print(d.round(5).to_string(index=False))
