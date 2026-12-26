"""Compare discrimination by the original and polished shock fit on the same parents."""
from precision_metrics import *
from precision_data import bank
from precision_pair import paired_input
from precision_trade import read,prob
from precision_policy import rules
from scipy.special import expit

def cooling(x,n):
    a=paired_input(x,True)
    gain=a.free_cool_gain
    diff=(np.expm1(a.free_arn_loss)-np.expm1(a.free_cool_loss))*n
    # Two extra parameters in the cooling hypothesis. A bounded evidence score, not a posterior.
    evidence=expit(.5*diff-np.log(n))
    return gain,evidence

def summarize():
    d=baseline()
    p=cohort()
    tr=p.query("status=='train'")
    order=['Ia','II','Ibc']
    prior=tr.family.value_counts(normalize=True).reindex(order).values
    x=bank(p.index)
    assert x.index.equals(p.index)
    f=read('decisions_by_parent',d)
    z=read('pair_all',d)
    o=prob(d,'final')
    matched=prob(z,'fixed')
    data={name:read(name,d)[order].to_numpy() for name in ['screen','late']}
    observations=[]
    signals=[]
    focus=d.y.eq(1)|d.label.eq('SN IIb')
    risk=d[['routed_boundary_'+str(day) for day in [30,60,90]]].mean(axis=1)
    for model,q in data.items():
        if model=='late':
            fitted=pd.read_parquet(DEST/'refined_base.parquet').loc[p.index]
            x[fitted.columns]=fitted
        gain,evidence=cooling(x,p.n)
        for name,val in [('gain',gain),('evidence',evidence)]:
            for key,subset in [('earlier',tr),('later',d),('queue',d[d.old_cut])]:
                r=subset[subset.label.eq('SN IIb')|subset.y.eq(1)]
                b=r.y.eq(0)
                v=val.loc[r.index]
                signals.append(dict(model=model,variable=name,split=key,N=len(r),IIb=b.sum(),
                    AUC=roc_auc_score(b,v),IIb_median=v[b].median(),Ibc_median=v[~b].median()))
        for key,penalty in [('expert',risk),('cooling',evidence.loc[d.index]),('average',.5*(risk+evidence.loc[d.index]))]:
            new=rules(o,q,matched,prior,penalty.to_numpy(),d.n)
            for tag in ['pool','pool_mild','pool_full','pool_mild_sparse_old','pool_full_sparse_old','pool_mild_sparse_union']:
                s=new[tag]
                keep=s>1
                r=dict(model=model,penalty=key,rule=tag,**decision(d,keep),
                     cost_retained=int((keep&d.old_cost)@d.y),
                     AP_score=average_precision_score(d.y,s),AUC_IIb=roc_auc_score(d.y[focus],s[focus]))
                observations.append(r)
                if key=='expert' and tag=='pool_mild_sparse_old':
                    if model=='screen':
                        np.testing.assert_allclose(s,f[tag])
                    a=d.assign(new_keep=keep,old_keep=d.old_cost)
                    byyear=[]
                    for year,g in a.groupby('year'):
                        for how in ['new_keep','old_keep']:
                            byyear.append(dict(year=year,arm=how,**decision(g,g[how])))
                    pd.DataFrame(byyear).to_csv(DEST/f'years_{model}.csv',index=False)
        # Input queue used only for explicitly conditional retention checks.
        p2=cost_ratio(q,prior)
        audit=d[['oid','label','n','year','old_cut','preserve','old_cost']].copy()
        audit['gain']=gain
        audit['evidence']=evidence
        audit['score']=p2
        audit['veto']=d.old_cut&((p2*z.fixed_ratio)>=.01)
        audit.to_csv(DEST/f'cooling_{model}.csv')
        print(model,'veto',decision(d,audit.veto),flush=True)
    b=pd.DataFrame(signals)
    b.to_csv(DEST/'cooling_signal.csv',index=False)
    print(b.round(4).to_string(index=False))
    a=pd.DataFrame(observations)
    a.to_csv(DEST/'cooling_cost.csv',index=False)
    print(a.query("rule=='pool_mild_sparse_old' or (fp<=49 and tp>=65)").round(4).to_string(index=False))

if __name__=='__main__':
    summarize()

