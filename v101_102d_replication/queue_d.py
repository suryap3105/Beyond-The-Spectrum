"""Retrospective public-evidence priorities. Unknown outcomes are tracked without pseudo labels."""
from common_d import *
def run():
    check('predictions');h=dload('observations');ref=dload('verified').loc[h.index];x=dload('parent_audit')
    assert np.array_equal(h.index,x.index)
    cols=[a+'_'+b+'_decision' for a in ('ordinary','guard') for b in POLS]
    flag=(x[cols]==2).any(axis=1)
    unresolved=(h.status=='sparse')&~ref.class_ok
    k=h.loc[unresolved,['parent','ra','dec','alias_list','trigger','fold','assigned','stratum','probability']].copy()
    k['reason']=ref['case'];k['flag']=flag
    k['trigger_month']=pd.to_datetime(k.trigger,unit='D',origin='1858-11-17').dt.strftime('%Y-%m')
    k['draw_rank']=[digest('verification',p) for p in k.parent]
    k['prioritization']='other';k.loc[k.flag,'prioritization']='called'
    k['verification_probability']=np.where(k.flag,1.,0.)
    for key,g in k.groupby(['stratum','trigger_month']):
        a=g[~g.flag];n=min(len(a),sum(g.flag))
        if len(a)==0:continue
        k.loc[a.index,'verification_probability']=n/len(a)
        k.loc[a.sort_values('draw_rank').head(n).index,'prioritization']='comparison'
    k['V11_eligible']=False;k['training_allowed']=False
    save(k,'verification_queue')
    audit=k[k.prioritization!='other'].sort_values('draw_rank')[['parent','ra','dec','alias_list','trigger']].copy()
    for name in ['spectrum_id','instrument','spectrum_utc','report_id','report_utc','class_receipt_utc','subtype','source_url','reviewer','revision','decision']:audit[name]=''
    save(audit,'review_form')
    assert not k.training_allowed.any() and not k.V11_eligible.any()
    # Exact intervals concern the selected labeled subset. They cannot adjust for missing verification.
    from scipy.stats import binomtest
    rows=[]
    for pol in POLS:
        for m in ('ordinary','guard'):
            t=x.loc[h.status=='sparse',m+'_'+pol+'_decision'].eq(2)
            y=ref.truth.loc[t.index];valid=y.notna()
            for metric,mask in [('recall',y.eq('Ibc')),('FPR',valid&y.ne('Ibc')),('precision',valid&t)]:
                hits=int((mask&(y.eq('Ibc') if metric=='precision' else t)).sum())
                n=int(mask.sum())
                lo,hi=binomtest(hits,n).proportion_ci(.95) if n else (np.nan,np.nan)
                rows.append(dict(policy=pol,mode=m,metric=metric,n=n,hits=hits,lower95=lo,upper95=hi,
                    unknown_calls=int((t&~valid).sum()),call_verification_fraction=(valid&t).sum()/t.sum() if t.any() else np.nan))
    pd.DataFrame(rows).to_csv(R/'verified_intervals.csv',index=False)
    print(k.prioritization.value_counts(),flush=True)
if __name__=='__main__':run()
