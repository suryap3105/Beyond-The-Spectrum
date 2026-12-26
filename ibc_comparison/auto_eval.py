"""Compare finalized automatic predictions with the archived BTS classifications."""
from auto_data import OUT,HERE,BTS,digest,pd,np,json
from scipy.stats import binomtest

def wilson(x,n):
    if not n:return (np.nan,np.nan)
    p=x/n
    c=1.96**2
    a=(p+c/(2*n))/(1+c/n)
    h=1.96*np.sqrt(p*(1-p)/n+c/(4*n*n))/(1+c/n)
    return max(0,a-h),min(1,a+h)

def results(d,k,base):
    t=d.family.eq('Ibc')
    tp=int((t&k).sum())
    fp=int((~t&k).sum())
    def metric(y,n):return float(y/n) if n else np.nan
    m=int(t.sum())
    n=len(t)-m
    rec=metric(tp,m)
    fpr=metric(fp,n)
    precision=metric(tp,tp+fp)
    f1=metric(2*tp,m+tp+fp)
    row=dict(n=len(t),positive=m,negative=n,tp=tp,fp=fp,fn=m-tp,tn=n-fp,precision=precision,
             recall=rec,f1=f1,fpr=fpr,gained=int((t&k&~base).sum()),lost=int((t&~k&base).sum()),
             new_fp=int((~t&k&~base).sum()),removed_fp=int((~t&~k&base).sum()))
    for label,mask in [('Ia',d.family.eq('Ia')),('IIb',d.type.eq('SN IIb')),
                       ('otherII',d.family.eq('II')&d.type.ne('SN IIb'))]:
        row[label]=int((k&mask).sum())
        row[label+'_total']=int(mask.sum())
    for name,x,total in [('recall',tp,m),('precision',tp,tp+fp),('fpr',fp,n)]:
        row[name+'_lo'],row[name+'_hi']=wilson(x,total)
    for key,before,after in [('tp','lost','gained'),('fp','removed_fp','new_fp')]:
        discordant=row[before]+row[after]
        row[key+'_paired_p']=binomtest(row[after],discordant).pvalue if discordant else 1.
    row['recall_target']=rec>=70/107
    row['fpr_target']=fpr<=20/2657
    assert sum(row[k] for k in ['Ia','IIb','otherII'])==fp
    return row
def evaluate():
    lock=json.loads((OUT/'forecast.json').read_text())
    assert digest(OUT/'model.json')==lock['freeze']
    seal=json.loads((OUT/'model.json').read_text())
    assert all(digest(HERE/k)==val for k,val in seal['files'].items())
    assert set(lock['predictions'])==set(seal['arms'])
    for arm,key in lock['predictions'].items():
        assert digest(OUT/f'forecast_{arm}.csv')==key
    selected=pd.read_csv(OUT/'selection.csv',index_col='parent')
    labels=pd.read_csv(BTS,usecols=['IAUID','ZTFID','type'])
    labels=labels[labels.ZTFID.isin(selected.oid)&labels.IAUID.isin('SN'+selected.index)].copy()
    labels['parent']=labels.IAUID.str[2:]
    labels=labels.set_index('parent').loc[selected.index]
    assert labels.ZTFID.equals(selected.oid)
    def family(v):
        if v in ['SN Ib','SN Ib/c','SN Ic','SN Ic-BL']:return 'Ibc'
        if str(v).startswith('SN Ia'):return 'Ia'
        if str(v).startswith('SN II'):return 'II'
        return 'excluded'
    labels['family']=labels.type.map(family)
    flow=pd.crosstab(selected.status,labels.family)
    flow.to_csv(OUT/'external_coverage.csv')
    print('Photometric coverage',flow.to_string(),flush=True)
    info=pd.read_parquet(OUT/'info.parquet')
    a=info.join(labels[['type','family']])
    rows=[]
    for arm in seal['arms']:
        q=pd.read_csv(OUT/f'forecast_{arm}.csv',index_col='parent')
        assert q.index.equals(a.index) and q.index.is_unique
        keep=a.family.ne('excluded')
        d=a[keep].copy()
        q=q.loc[d.index]
        d.join(q).to_csv(OUT/f'external_{arm}.csv')
        for tag,m in [('all',d.n>0),('outside_archive',~d.prior_archive),('sparse',d.n<14),
                      ('dense',d.n>=14),('z',d.z.notna()),('missing',d.z.isna())]:
            for policy in ['previous','conservative','automatic','recovery','expanded','stable','initial','screened','rolling']:
                if policy not in q:continue
                assert pd.api.types.is_bool_dtype(q[policy])
                rows.append(dict(arm=arm,group=tag,decision=policy,**results(d[m],q.loc[m,policy],q.loc[m,'previous'])))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'external_metrics.csv',index=False)
    s=t[t.group.isin(['all','outside_archive'])&t.decision.isin(['previous','automatic','rolling'])]
    print(s[['arm','group','decision','n','positive','tp','fp','precision','recall','f1','fpr','Ia','IIb','otherII','gained','lost']].round(4).to_string(index=False))
    (OUT/'outcome_audit.json').write_text(json.dumps(dict(catalog=digest(BTS),predictions=lock['predictions'],metrics=digest(OUT/'external_metrics.csv')),indent=2))
if __name__=='__main__':evaluate()

