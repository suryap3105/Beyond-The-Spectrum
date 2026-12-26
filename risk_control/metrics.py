"""Retrospective analysis only. Never recompute a model or a threshold here."""
from verify_sample import design,ipw,V
from protocol import *
from scipy.stats import beta
VAL=BASE/'validation'
AUD=BASE/'audit'
SP=BASE/'sparse'
def bounds(n,k):
    if n==0:return np.nan,np.nan
    return (float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.)
def interval(row,metric,k,n):
    row[metric]=k/n if n else np.nan
    row[metric+'_lo'],row[metric+'_hi']=bounds(n,k)
def config():
    return dict(configuration_sha256=sha(W/'protocol.json'),threshold_sha256=sha(W/'thresholds.json'),
                evidence='exposed retrospective')
def cohort(key,m,y):
    return dict(period=key,survey=m.survey.iloc[0],start=date(m.start.min()),last_trigger=date(m.start.max()),
                window_end=date(m.start.max()+90),parents=len(m),ibc=int(y.sum()),controls=int((~y).sum()))
def outer():
    cfg,params,allq=locked()
    m=pd.read_parquet(W/'parents.parquet')
    v=m[m.role.eq('outer')].copy()
    hist=pd.read_csv(D/'events.csv',low_memory=False,index_col='parent')
    a=hist[hist.arm.eq('assisted')].loc[v.index]
    assert a.index.is_unique and a.oid.equals(v.oid) and a.period.equals(v.block)
    v=v.join(a[['label','protected','automatic','initial','n']].rename(columns={'n':'old_n'}))
    v['kind']=v.label.map(group)
    v['y']=v.kind.eq(1)
    assert (v.loc[v.block.eq('2021-23'),'y']&v.loc[v.block.eq('2021-23'),'protected']).sum()==74
    return v,allq
def dates(m):
    return dict(train_from=date(m.start.min()),train_last_trigger=date(m.start.max()),train_last_window=date(m.start.max()+90))
def metrics(v,h,arm,call,score,admit,key):
    y=v.y
    neg=~y
    sp=v.n.lt(14)
    tp=int((y&call).sum())
    fp=int((neg&call).sum())
    rows=cohort(key,v,y)
    rows.update(horizon=h,arm=arm,tp=tp,fp=fp,fn=int(y.sum()-tp),tn=int(neg.sum()-fp),
                protected=int((y&v.protected).sum()),retained=int((y&call&v.protected).sum()),
                retained_admission=int((y&admit&v.protected).sum()),added=int((y&call&~v.protected).sum()),
                failed_admission=int((y&~admit).sum()),below_threshold=int((y&admit&~call).sum()))
    for label,num,den in [('recall',tp,y.sum()),('fpr',fp,neg.sum()),('precision',tp,tp+fp)]:
        interval(rows,label,num,den)
    for name,s in [('IIb',v.kind.eq(2)),('pec',v.kind.eq(3)),('Iax',v.label.eq('SN Iax')),('Ia_pec',v.label.eq('SN Ia-pec')),
                   ('bg',v.label.eq('SN Ia-91bg')),('other_Ia',v.kind.eq(0)),('other_II',v.kind.eq(4)),
                   ('sparse',sp&y),('dense',~sp&y),('no_fit',v.status.ne('fit')&y)]:
        rows[name]=int((call&s).sum())
        rows[name+'_n']=int(s.sum())
        interval(rows,name+'_rate',rows[name],rows[name+'_n'])
    rows['auc']=roc_auc_score(y,score)
    rows['ap']=average_precision_score(y,score)
    rows['pauc']=roc_auc_score(y,score,max_fpr=ALPHA)
    rows['recall_pass']=rows['recall']>=SPEC['recall']
    rows['fpr_pass']=rows['fpr']<=ALPHA
    if arm in ARMS:
        unc=v[arm+'_call'].eq('uncertain')
        rows.update(uncertain=int(unc.sum()),uncertain_ibc=int((unc&y).sum()),not_selected=int((~call&~unc).sum()))
    return rows
def analyze():
    cfg,params,allq=locked()
    v,_=outer()
    m=pd.read_parquet(W/'parents.parquet')
    y=truth(['calibration']).map(group).eq(1)
    common={**config(),**dates(m[m.role.isin(['fit','refit_only','inner'])])}
    rows=[];admission=[];picks=[];cal=[];checks=[]
    for _,r in params.iterrows():
        area=m[(m.role=='calibration')&(m.survey==r.survey)]
        q=allq.xs(r.horizon,level='horizon').loc[area.index]
        positive=y.loc[area.index]
        selected=q[r.arm+'_call'].eq('automatic')
        row={**common,**cohort('calibration',area,positive),**r.to_dict(),
             'primary':(r.survey=='ZTF' and r.arm=='combined' and r.horizon==90),
             'status':'insufficient' if pd.isna(r['rank']) else 'rank available conditional on assumptions',
             'held_out_tp':int((selected&positive).sum()) if r.survey=='ZTF' else None}
        if r.survey=='ZTF':
            interval(row,'held_out_recall',row['held_out_tp'],int(positive.sum()))
            row['previous_rank_bound']=bound(int(r.n),int(r['rank'])-1)
        cal.append(row)
    pd.DataFrame(cal).to_csv(R/'calibration_results.csv',index=False)
    for h in DAYS:
        q=v.join(allq.xs(h,level='horizon'))
        if h==90:assert q.n.eq(q.old_n).all()
        for key,t in [*list(q.groupby('block')),('all_outer',q),('2025-H1_26',q[q.year>=2025])]:
            y=t.y
            for arm in ARMS:
                k=t[arm+'_call'].eq('automatic')
                sel=t[arm+'_admit']
                rows.append({**common,**metrics(t,h,arm,k,t[arm],sel,key)})
                rescued=sel&~t.physical_admit
                missing=~t.initial&t.n.lt(14)&y if h==90 else None
                rec=dict(**common,**cohort(key,t,y),horizon=h,arm=arm,
                     admitted=int(sel.sum()),admitted_ibc=int((sel&y).sum()),admitted_controls=int((sel&~y).sum()),
                     recovered_vs_physical=int((rescued&y).sum()),extra_controls_vs_physical=int((rescued&~y).sum()),
                     unknown_fit=int((t.status.ne('fit')).sum()),unfit_admitted=int((t.status.ne('fit')&sel).sum()),
                     numerical_failures=int(t.status.eq('failed').sum()),
                     no_fit_ibc=int((t.status.ne('fit')&y).sum()),no_fit_ibc_admitted=int((t.status.ne('fit')&y&sel).sum()),
                     sparse_ibc=int((t.n.lt(14)&y).sum()),sparse_admitted=int((t.n.lt(14)&y&sel).sum()),
                     sparse_automatic=int((t.n.lt(14)&y&k).sum()),final_tp=int((k&y).sum()),final_fp=int((k&~y).sum()))
                interval(rec,'admission_recall',rec['admitted_ibc'],int(y.sum()))
                interval(rec,'control_admission',rec['admitted_controls'],int((~y).sum()))
                interval(rec,'sparse_recall',rec['sparse_admitted'],rec['sparse_ibc'])
                if missing is not None:
                    rec.update(old_sparse_missed=int(missing.sum()),old_misses_recovered=int((missing&sel).sum()),
                        old_misses_automatic=int((missing&k).sum()),old_unadmitted_and_lost=int((missing&~t.automatic).sum()),
                        old_unadmitted_and_lost_recovered=int((missing&~t.automatic&sel).sum()))
                admission.append(rec)
            if h==90:
                for ref in ['automatic','protected','initial']:
                    rows.append({**common,**metrics(t,h,ref,t[ref],t[ref].astype(float),t[ref],key),
                                 'train_from':'see archived protocol','train_last_trigger':'historical','train_last_window':'historical',
                                 'configuration_sha256':sha(W/'sources.json'),'threshold_sha256':'historical'})
                for family,code,col in [('IIb',2,'IIb'),('pec',3,'pec')]:
                    for domain,mask in [('all',t.n>0),('protected',t.protected),('admitted',t.combined_admit)]:
                        sub=t[mask&t.kind.isin([1,code])]
                        rival=sub.kind.eq(code)
                        if rival.nunique()<2:continue
                        checks.append(dict(period=key,task=family,sample=domain,n_target=int(rival.sum()),ibc=int((~rival).sum()),
                                    auc=roc_auc_score(rival,sub[col]),**common))
        if h==90:
            q.to_csv(VAL/'parent_outcomes.csv',index_label='parent')
            q[q.y&q.protected].to_csv(AUD/'protected_identities.csv',index_label='parent')
    pd.DataFrame(rows).to_csv(VAL/'chronological.csv',index=False)
    pd.DataFrame(admission).to_csv(SP/'admission_recovery.csv',index=False)
    pd.DataFrame(checks).to_csv(VAL/'subtype_diagnostics.csv',index=False)
    s=design()
    labels=pd.concat([v.label,truth(['calibration'])]).loc[s.index]
    labels.to_csv(V/'catalogue_only.csv',index_label='parent')
    for period,g in [('all_outer',s[s.role.eq('outer')]),*list(s[s.role.eq('outer')].groupby('year'))]:
        pick=g[g.draw]
        picks.append(dict(period=period,eligible=len(g),draw=len(pick),label_source='catalogue proxy only',**common,
                      **ipw(pick,labels.loc[pick.index].map(group).eq(1))))
    pd.DataFrame(picks).to_csv(V/'ipw_catalogue_check.csv',index=False)
    print('Evaluated',len(v),'outer parents. Results stored separately.',flush=True)
if __name__=='__main__':analyze()

