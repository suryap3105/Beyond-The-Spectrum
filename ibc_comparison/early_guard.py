"""Admission and rejection for a high-recall queue. All decisions are functions of pre-cut inputs."""
from early_decisions import *
from scipy.special import expit

def policies(screen_score,legacy,independent,reference,accepted,odds,early,upper,expert,relative,shock):
    # False-positive control above 3 times the training IIb odds.
    clear=odds<=3
    force=np.exp(.5*early)
    base=(reference&accepted&clear)
    auto=(screen_score*force>1)&accepted&clear
    strong=(screen_score>1)&(independent>2)&clear
    general=(screen_score>1)&(independent>1)&clear
    # Reinstate cases on independent corroboration without applying a target-label threshold.
    calls={'filter':base,'strict':base|strong,'expanded':base|general,'automatic':auto,
           'auto_control':(screen_score>1)&accepted&clear,
           'force_only':(screen_score*force>1),'auto_iib_only':(screen_score>1)&clear,
           'prior_filter':legacy,'original':screen_score>1}
    # Jointly require the new early+host model and the redshift-free check in a rescue.
    methods={
        'corroborated': (expert>1)&(independent>1),
        'strong_free':(independent>2),
        'balanced':(expert*independent>2),
        'consensus':(relative>1)&(independent>1),
        'high_confidence':(relative>2)&(independent>2),
        'physical':(upper>0)&(independent>1),
        'rare':(expert>2)&(relative>1)}
    for name,m in methods.items():
        reason=m&clear
        calls['auto_'+name]=auto|(reason&(screen_score>.5))
        calls['extend_'+name]=base|strong|(reason&(screen_score>1))
    # Independent physical warning can only strengthen a pre-existing IIb warning.
    for level in [1.,1.5,2.]:
        conflict=(odds>=level)&(shock>.1)
        calls['shock_auto_'+str(level)]=auto&~conflict
        calls['shock_strict_'+str(level)]=(base|strong)&~conflict
    return calls

def evaluate():
    d,b,prior,pair,screen=inputs()
    t=pd.read_parquet(ROOT/'scores.parquet').loc[d.index]
    s=t.scores
    g=t.gates
    a=t.other
    prev=d.old_cut&b.veto_keep
    assert np.array_equal(prev,b.veto_keep)
    prior_iib=pd.read_csv(ROOT/'specialist.csv').query("name=='fixed_transfer'").prior.iloc[0]
    odds=a.fixed_risk/(1-a.fixed_risk)*(1-prior_iib)/prior_iib
    edge=2*np.log(s.fixed_forced/b.new_ratio)
    bound=2*np.log(s.fixed_censored/b.new_ratio)
    ratios=a.fixed_ratio
    # For automatic calls the common confirmation condition applies outside the reference set as well.
    cover=g.fixed_legacy>=1
    choices=policies(b.new_ratio,prev,pair.free_ratio,d.old_cut,cover,odds,edge,bound,ratios,a.paired_ratio,b.cool_gain)
    f=pd.DataFrame(choices,index=d.index)
    assert (f['filter']==(g.fixed_iib.ge(1)&d.old_cut)).all()
    f.to_csv(ROOT/'policy_calls.csv')
    rows=[]
    for name,k in f.items():
        r=decision(d,k)
        r.update(arm=name,retained68=int((k&b.new_call)@d.y),prior67=int((k&b.expanded_queue)@d.y),
                 fp36=int((b.at36&k)@(1-d.y)),fp63=int((d.old_cut&k)@(1-d.y)))
        for y in sorted(d.year.unique()):
            r[f'tp{y}']=int((k&d.year.eq(y))@d.y)
            r[f'fp{y}']=int((k&d.year.eq(y))@(1-d.y))
        rows.append(r)
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'policies.csv',index=False)
    print(out[['arm','tp','fp','retained','retained68','prior67','IIb','Ia','II_other','sparse','fp36','F1']].round(4).to_string(index=False))
    forced=pd.read_parquet(ROOT/'forced.parquet')
    sources=forced.groupby('parent').source.agg(lambda z:','.join(sorted(set(z))))
    print('changes due to early flux',sources.reindex(d.index[f.force_only!=b.new_call]).value_counts().to_dict())
    print('Main recoveries',d.loc[f.automatic&~b.new_call,'label'].value_counts().to_dict())
    print('Main removals',d.loc[~f.automatic&b.new_call,'label'].value_counts().to_dict())
    return f

if __name__=='__main__':
    with threadpool_limits(limits=1):
        evaluate()

