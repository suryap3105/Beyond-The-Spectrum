"""Diagnostics on the locked forecasts only. Do not estimate any new decision threshold."""
from metrics import *
def run():
    v,p=outer()
    m=pd.read_parquet(W/'parents.parquet')
    cfg,params,_=locked()
    common=config()
    splits=[];rate=[]
    for key,roles in [('training',['fit']),('selection',['inner']),('refit_gap',['refit_only']),
                      ('final_refit',['fit','inner','refit_only']),('threshold',['calibration'])]:
        a=m[m.role.isin(roles)]
        y=truth(roles).map(group)
        for survey,g in a.groupby('survey'):
            splits.append({**common,**cohort(key,g,y.loc[g.index].eq(1)), 'IIb':int(y.loc[g.index].eq(2).sum()),
                           'pec':int(y.loc[g.index].eq(3).sum()),'sources':'; '.join(sorted(g.source.unique()))})
    for key,g in v.groupby('block'):
        splits.append({**common,**cohort(key,g,g.y),'IIb':int(g.kind.eq(2).sum()),'pec':int(g.kind.eq(3).sum()),'sources':', '.join(sorted(g.source.unique()))})
    pd.DataFrame(splits).to_csv(AUD/'cohorts.csv',index=False)
    for sub in ['inner','final']:
        for h in DAYS:
            for pf in ['known','free']:
                _,_,idx=joblib.load(W/f'{sub}_{h}_{pf}.joblib')
                y=truth(['fit','inner','refit_only']).loc[idx].map(group).eq(1)
                assert not set(idx)&set(m.index[m.role.isin(['calibration','outer'])])
                g=m.loc[idx]
                rate.append({**common,**dates(g), 'stage':sub, 'arm':pf, 'day':h, 'parents':len(y),'ibc':int(y.sum()),
                             'ztf':int((g.survey=='ZTF').sum()), 'atlas':int((g.survey=='ATLAS').sum()), 'controls':int((~y).sum())})
    pd.DataFrame(rate).to_csv(AUD/'fit_population.csv',index=False)
    groups=[];ident=[];stress=[]
    d=v.join(p.xs(90,level=1))
    for key,g in [('2021-23',d[d.block=='2021-23']),('all_outer',d)]:
        for arm in ARMS:
            mask=g[arm+'_admit']
            raw=g[arm+'_raw']
            rank=g[arm]
            y=g.y
            ctr=rank[~y].to_numpy()
            # A control tied with or ahead of a positive is unavoidable for a strict scalar threshold retaining it.
            conflict=np.array([(ctr>=s).sum() for s in rank[y]])
            keep=g.loc[y,'protected'].values
            rec={**common,'period':key,'arm':arm,'ibc':int(y.sum()),'controls':len(ctr),
                 'protected':int(keep.sum()),'protected_blocked_by_more_than_20_controls':int((conflict[keep]>20).sum()),
                 'ibc_blocked_by_more_than_20_controls':int((conflict>20).sum()),
                 'most_controls_ahead_of_a_protected':int(conflict[keep].max()),
                 'raw_auc_available':roc_auc_score(y[raw.notna()],raw.dropna()),
                 'raw_support':int(raw.notna().sum()),'gated_auc':roc_auc_score(y,rank),'pauc':roc_auc_score(y,rank,max_fpr=ALPHA)}
            groups.append(rec)
            if key=='2021-23':
                for k,n in zip(g.index[y],conflict):ident.append(dict(parent=k,arm=arm,protected=bool(g.at[k,'protected']),controls_at_least_as_high=int(n),
                                                  admitted=bool(mask[k]),outcome=g.at[k,arm+'_call']))
    pd.DataFrame(groups).to_csv(AUD/'ranking.csv',index=False)
    pd.DataFrame(ident).to_csv(AUD/'rank_conflicts.csv',index=False)
    inp=observations('inner')
    valid=m.index[m.role.eq('inner')&m.survey.eq('ZTF')]
    for h in DAYS:
        a=day('inner',h,inp).loc[valid]
        t=p.xs(h,level=1)
        for arm in ['baseline','temporal','physical']:
            for role in ['inner','calibration','outer']:
                if role=='inner':s=a[arm].dropna()
                else:s=t.loc[m.index[m.role.eq(role)&m.survey.eq('ZTF')],arm+'_raw'].dropna()
                cut=cfg['cuts'][str(h)][arm]
                stress.append(dict(horizon=h,stage=role,arm=arm,n=len(s),min=s.min(),median=s.median(),max=s.max(),gate=cut,admitted=int((s>=cut).sum())))
    pd.DataFrame(stress).to_csv(SP/'gate_transfer.csv',index=False)
    stats=[]
    for kind,code in [('pec',3),('IIb',2),('ordinary_Ia_and_91T',0),('other_II',4),('Ibc',1)]:
        for period,q in [('all_outer',d),*list(d.groupby('block'))]:
            sub=q[q.kind.eq(code)]
            a=dict(period=period,type=kind,total=len(sub),old_automatic=int(sub.automatic.sum()),old_protected=int(sub.protected.sum()),
                physical_admitted=int(sub.physical_admit.sum()),temporal_admitted=int(sub.temporal_admit.sum()),combined_admitted=int(sub.combined_admit.sum()),
                uncertain=int(sub.combined_call.eq('uncertain').sum()),automatic=int(sub.combined_call.eq('automatic').sum()))
            interval(a,'selected',a['automatic'],len(sub))
            stats.append(a)
    pd.DataFrame(stats).to_csv(VAL/'subtype_breakdown.csv',index=False)
    print('Audit complete',flush=True)
if __name__=='__main__':run()

