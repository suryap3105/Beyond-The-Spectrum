"""Sampling and follow-up gaps in the frozen historical denominator. Never impute unobserved outcomes."""
from shared import *
def main():
    C.verify(R/'design_seal.json')
    s=df(R/'screen.csv.gz')
    f=df(R/'target.csv')
    s['stage']=np.select([~s.usable,s.quality],['insufficient','well'],default='sparse')
    s['route']=s.instrument.fillna('unrecorded')
    s['subset']=s.index.isin(f.index)
    s['old_retained']=s.old&s.admitted
    s['added']=~s.old&s.admitted
    s['record']=s.spec_record.notna()
    s['label_missing']=s.bound.isna()
    for cls in B.CL:s[cls]=s.admitted&s.truth.eq(cls)
    counts=dict(total=('usable','size'),usable=('usable','sum'),target=('subset','sum'),evidence_record=('record','sum'),missing_bound=('label_missing','sum'),veto=('veto','sum'),conflict=('conflict','sum'),
        retained=('old_retained','sum'),recovered=('added','sum'),admitted=('admitted','sum'),Ia=('Ia','sum'),II=('II','sum'),Ibc=('Ibc','sum'))
    a=s.groupby(['year','field','depth_bin','stage','route'],dropna=False).agg(**counts)
    assert a.total.sum()==len(s) and a.admitted.sum()==4178
    a.to_csv(R/'followup.csv')
    # Marginal coverage by season and depth, for observed BTS overlap only.
    focus=s.loc[f.index].copy()
    for idx,label in [(['year'],'season'),(['year','depth_bin'],'depth'),(['field'],'field')]:
        m=focus.groupby(idx,dropna=False).agg(**counts)
        m['unresolved']=m.total-m.admitted
        m['coverage_before']=m.retained/m.total
        m['coverage_after']=m.admitted/m.total
        assert m.total.sum()==1087 and m.admitted.sum()==932
        m.sort_values(['unresolved','total'],ascending=False).to_csv(R/('target_'+label+'.csv'))
    pending=focus[~focus.admitted].copy()
    pending['next_evidence']=pending.reason.map({'conflict':'independent type or position adjudication',
        'prior_record':'recover first discovery and source timestamps','unverified_or_other':'confirm dated spectroscopy and class scope',
        'undated':'establish label availability','no_parent':'resolve identity'})
    assert pending.next_evidence.notna().all() and not pending.veto.any()
    cols=['parent','trigger','year','field','depth_bin','nights','reason','next_evidence','spec_id','classification_receipt_mjd','first_alert_receipt_mjd']
    dump_frame(pending[cols].sort_values(['year','field']),'review_queue.csv')
    print('Target',len(f),'before',focus.old_retained.sum(),'after',focus.admitted.sum(),'unresolved',pending.reason.value_counts().to_dict())
    print('Survey fields',len(m),'prior with no eligible parents',sum(m.retained==0),'now',sum(m.admitted==0))
    print('Target Ibc',sum(focus.Ibc),'original',sum(focus.Ibc&focus.old))
    print('Clock status',s.groupby(['stage']).agg(n=('trigger','size'),prehistory=('has_pretrigger_history','sum'),dated=('record','sum')).to_string())
if __name__=='__main__':main()
