"""Post-forecast descriptive error decomposition, without selecting thresholds or changing calls."""
from auto_data import OUT,np,pd,digest,json
from scipy.stats import fisher_exact

def audit():
    # All calculations use predictions finalized before the label join.
    audit=json.loads((OUT/'outcome_audit.json').read_text())
    assert digest(OUT/'external_metrics.csv')==audit['metrics']
    p=pd.read_csv(OUT/'development_base.csv',index_col='parent')
    q=pd.read_csv(OUT/'external_assisted.csv',index_col='parent').rename(columns={'type':'label'})
    cfg=pd.read_csv(OUT/'external_metrics.csv')
    for arm,sha in audit['predictions'].items():
        path=OUT/f'forecast_{arm}.csv'
        assert digest(path)==sha
        pred=pd.read_csv(path,index_col='parent')
        a=pd.read_csv(OUT/f'external_{arm}.csv',index_col='parent')
        assert a.automatic.equals(pred.loc[a.index,'automatic'])
    assert set(p.oid).isdisjoint(q.oid) and p.index.intersection(q.index).empty
    assert p.automatic[p.preserve].all() and p.preserve.sum()==65
    rows=[]
    def groups(t):
        pos=t.family.eq('Ibc')
        return {'sparse Ibc':pos&t.n.lt(14),'dense Ibc':pos&t.n.ge(14),
                'Ia':t.family.eq('Ia'),'IIb':t.label.eq('SN IIb'),
                'other II':t.family.eq('II')&t.label.ne('SN IIb')}
    g,h=groups(p),groups(q)
    assert pd.DataFrame(g).sum(axis=1).eq(1).all()
    assert pd.DataFrame(h).sum(axis=1).eq(1).all()
    for name in g:
        x=p.loc[g[name],'automatic']
        y=q.loc[h[name],'automatic']
        expected=len(y)*x.mean()
        rows.append(dict(group=name,n_earlier=len(x),earlier=x.sum(),rate_earlier=x.mean(),
                     n_2024=len(y),selected_2024=y.sum(),rate_2024=y.mean(),
                     expected_at_old_rate=expected,difference=y.sum()-expected,
                     fisher_p=fisher_exact([[x.sum(),(~x).sum()],[y.sum(),(~y).sum()]]).pvalue))
    a=pd.DataFrame(rows)
    a.to_csv(OUT/'external_shift.csv',index=False)
    print(a.round(4).to_string(index=False))
    b=a.iloc[:2]
    c=a.iloc[2:]
    print('cadence-standardized expected recall',b.expected_at_old_rate.sum()/b.n_2024.sum())
    print('family-standardized expected FPs',c.expected_at_old_rate.sum())
    for t in [p,q]:
        z=t[t.family.eq('Ibc')]
        print('positives',len(z),'sparse',z.n.lt(14).sum(),'median n',z.n.median())
    print('2024 false positive labels',q[q.automatic&q.family.ne('Ibc')].label.value_counts().to_dict())
    q[q.automatic&q.family.ne('Ibc')].to_csv(OUT/'external_errors.csv')
    print('2024 missed positive labels',q[~q.automatic&q.family.eq('Ibc')].label.value_counts().to_dict())
    for arm in ('assisted','blind'):
        a=cfg[(cfg.arm==arm)&(cfg.group=='all')&(cfg.decision=='automatic')].iloc[0]
        print(arm,'TP and FP needed at old target rates',int(np.ceil(70/107*a.positive)),int(np.floor(20/2657*a.negative)))
if __name__=='__main__':audit()

