"""Final corroboration rules, identity audits and paired count uncertainty."""
from early_decisions import *

QUEUE_ONLY=['confirmed_filter','confirmed_expansion','expanded_both','expanded_supported',
            'fixed_only','automatic_union','full_queue','full_recovery','screened_filter',
            'screened_queue','screened_recovery','screened_union','screened_both',
            'screened_all','screened_typeii','screened_cost',
            'panel_queue','panel_recovery','panel_union','panel_majority','panel_typeii']

def check_views(calls,views):
    """Count independent feature ablations above their own cross-fitted envelopes."""
    votes=sum(frame.gt(cuts.loose,axis=1).astype(int) for frame,cuts in views)
    assert len(views)==4 and votes.index.equals(calls.index)
    clear=votes.Ia.eq(0)
    out=calls.copy()
    out['ia_votes']=votes.Ia
    out['ii_votes']=votes.II
    for base,key in [('screened_queue','panel_queue'),('screened_recovery','panel_recovery'),
                     ('screened_union','panel_union'),('automatic_screened','automatic_panel'),
                     ('automatic_screened_recovery','automatic_panel_recovery')]:
        out[key]=out[base]&clear
    out['panel_majority']=out.full_queue&votes.Ia.lt(2)
    out['panel_typeii']=out.panel_queue&votes.II.lt(4)
    return out

def decide(score,coverage,free,original,ratios,risks,train_rate,shock,physical,competing,cuts):
    # Inputs are arrays of score ratios and fit diagnostics. No label or ID lookup.
    assisted,blind=ratios
    ri,rb=risks
    odds=ri/np.maximum(.001,1-ri)*(1-train_rate)/train_rate
    other=rb/np.maximum(.001,1-rb)*(1-train_rate)/train_rate
    danger=(odds>3)|((shock>.10)&(odds>1))
    danger_both=danger|(other>3)
    f=physical
    signed=f.signed_arn.values
    rival=np.minimum.reduce([f.signed_cool.values+1.,f.signed_plateau.values,f.signed_salt.values])
    benefit=np.tanh((rival-signed)/4.)
    backed=coverage>=1.
    oldcall=score>1
    auto_score=score*np.exp(.5*benefit)
    auto=(auto_score>1)&backed&~danger
    admit=oldcall&((free>2)|((free>1)&(assisted>1)))
    adjusted=assisted*np.exp(.5*benefit)
    joint=(auto_score>1)&((free>2)|((free>1)&(adjusted>1)))
    # Add a high-confidence second path for cases supported in both redshift modes.
    independent=(score>.5)&(assisted>2)&(np.sqrt(assisted*blind)>1)
    admitted=admit&~danger_both
    keep=original&backed&~danger_both
    conservative=keep|admitted
    full=keep|(joint&~danger_both)
    recovery=full|(independent&~danger_both)
    # Independent class comparisons use upper envelopes from cross-fitted training scores.
    mild=competing.gt(cuts.loose,axis=1)
    cc=~mild.Ia.values
    nonplateau=~mild.II.values
    rescue=(auto|independent)&~danger_both
    # Effects of physics and redshift are assessed both jointly and separately.
    return dict(risk_fixed=ri,risk_free=rb,shock=shock,forced_log_adjustment=.5*benefit,
       ia_log_odds=competing.Ia.values,ii_log_odds=competing.II.values,
       expert_fixed=assisted,expert_free=blind,prior_score=score,auto_score=auto_score,
       reject_iib=danger_both,automatic=auto,automatic_both=auto&~danger_both,
       automatic_recovery=rescue,automatic_screened=auto&cc,automatic_screened_recovery=rescue&cc,
       automatic_supported=(auto|(independent&(free>1)))&~danger_both,
       confirmed_filter=keep,confirmed_expansion=conservative,full_queue=full,
       full_recovery=recovery,screened_filter=keep&cc,screened_queue=full&cc,
       screened_recovery=recovery&cc,screened_union=(recovery|auto)&cc,
       screened_both=full&cc&nonplateau,screened_typeii=full&nonplateau,
       screened_all=full&~competing.gt(cuts['all'],axis=1).any(axis=1).values,
       screened_cost=full&~competing.gt(cuts.cost,axis=1).any(axis=1).values,
       expanded_both=conservative|(independent&~danger_both),
       expanded_supported=conservative|(independent&(free>1)&~danger_both),
       fixed_only=((original&backed)|admit)&~danger,
       automatic_union=conservative|auto)

def batch(d,b,pair,screen):
    a=pd.read_parquet(ROOT/'scores.parquet').loc[d.index]
    x=pd.read_parquet(ROOT/'early_fixed.parquet').loc[d.index]
    specialist=joblib.load(ROOT/'fixed_transfer.joblib')
    _,cuts=joblib.load(ROOT/'competing.joblib')
    competing=pd.read_parquet(ROOT/'competing.parquet').loc[d.index]
    v=a.other
    calls=pd.DataFrame(decide(b.new_ratio.values,a.gates.fixed_legacy.values,pair.free_ratio.values,d.old_cut.values,
              (v.fixed_ratio.values,v.free_ratio.values),(v.fixed_risk.values,v.free_risk.values),
              specialist.prior,b.cool_gain.values,x,competing,cuts),index=d.index)
    views=[(competing,cuts)]
    for block in ['shape','limits','host']:
        name='competing_'+block
        views.append((pd.read_parquet(ROOT/(name+'.parquet')).loc[d.index],joblib.load(ROOT/(name+'.joblib'))[1]))
    return check_views(calls,views)

def interval(d,k,ref):
    rng=np.random.default_rng(7352)
    rows={}
    delta=k.astype(int)-ref.astype(int)
    for name,y in [('tp',1),('fp',0)]:
        w=np.zeros(4000)
        for yr in sorted(d.year.unique()):
            sel=d.year.eq(yr)&d.y.eq(y)
            u,n=np.unique(delta[sel],return_counts=True)
            w+=rng.multinomial(sel.sum(),n/n.sum(),size=len(w))@u
        rows[name+'_diff']=delta[d.y.eq(y)].sum()
        rows[name+'_lo'],rows[name+'_hi']=np.quantile(w,[.025,.975])
    return rows

def analyze():
    d,b,prior,pair,screen=inputs()
    a=batch(d,b,pair,screen)
    r=pd.concat([b[['oid','label','family','y','year','old_cut','preserve','at36','sparse90','expanded_queue','new_call']],a],axis=1)
    r.to_csv(ROOT/'results.csv')
    r.loc[b.at36&d.y.eq(0)].to_csv(ROOT/'review36.csv')
    r.loc[d.old_cut&d.y.eq(0)].to_csv(ROOT/'review63.csv')
    flags=a.select_dtypes('bool').drop(columns='reject_iib')
    methods={'previous_auto':b.new_call,'previous_queue':b.expanded_queue,'reference':d.old_cut,**dict(flags.items())}
    groups={'all':d.n.gt(0),'sparse':d.n.lt(14),'dense':d.n.ge(14),'redshift':d.has_z,'missing':~d.has_z}
    groups.update({str(y):d.year.eq(y) for y in d.year.unique()})
    summary=[]
    for name,k in methods.items():
        for group,m in groups.items():
            cur=decision(d[m],k[m])
            cur.update(arm=name,group=group,N=int(m.sum()),positive=int(d.y[m].sum()),
                    prior67=int((k&m&b.expanded_queue)@d.y),prior68=int((k&m&b.new_call)@d.y),
                    fp36=int((k&m&b.at36)@(1-d.y)),fp63=int((k&m&d.old_cut)@(1-d.y)))
            if group=='all':
                ref=b.new_call if name.startswith('automatic') else b.expanded_queue
                cur.update(interval(d,k,ref))
            summary.append(cur)
    rows=pd.DataFrame(summary)
    rows.to_csv(ROOT/'results_metrics.csv',index=False)
    sel=rows[rows.group=='all']
    print(sel[['arm','tp','fp','retained','prior67','prior68','IIb','Ia','II_other','sparse','fp36','fp63','F1']].round(4).to_string(index=False))
    assert not sel.target.any() or (sel.retained.eq(65)&sel.fp.le(20)).any()
    print('changes in retained queue',flush=True)
    for tag in ['panel_queue','panel_recovery','automatic_panel','automatic_panel_recovery']:
        k=a[tag]
        ref=b.new_call if tag.startswith('automatic') else b.expanded_queue
        print(tag,'new',d.loc[k&~ref].label.value_counts().to_dict(),'removed',d.loc[~k&ref].label.value_counts().to_dict(),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        analyze()
