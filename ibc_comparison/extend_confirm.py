"""Cross-check Ia shoulders and common evidence for hydrogen-bearing competitors."""
from extend_corroborate import *

def secondary(s,x):
    logcost=.5*np.log(model('fixed')[2][0]/model('fixed')[2][-1])
    # Independent of the new Ia diagnostics for one view and of synthetic cadence for the other.
    warning=np.maximum(s['no_ia'].Ia,s['no_aug'].Ia)+logcost>0
    return warning&(x['fixed'].sed_shoulder>0)

def conflicts(old,s,x):
    a=s['fixed']
    b=s['free']
    f=x['fixed']
    p=model('fixed')[2]
    c=.5*np.log(p[1]/p[-1])
    # Require both stronger-than-prior IIb support and a second indication of hydrogen or cooling.
    checks={}
    for name in ['fixed','free','no_ia','no_flux','no_aug']:
        v=s[name]
        measures={
         'cooling':(old.shock>0)&(f.cool_gain>0),
         'onset':(f.arn_first>0)&(f.rise_shift>0),
         'hydrogen':(f.sed_IIb_preference>0)&(f.sed_line_contrast>0),
         'early_sed':(f.sed_IIb_preference>0)&(f.arn_first>0),
         'epoch':(f.rise_shift>1)&(old.shock>0),
         'positive':(f.arn_first>0)&(old.shock>0),
         'plateau':(f.sed_II_preference>0)&(old.ii_log_odds>0),
         'flat_tail':(f.ia_b1_55>.3)&(f.ia_fade1<.3),
         'slow_tail':(f.ia_b1_55>.3)&(old.ii_log_odds>0)}
        for test,m in measures.items():
            flag=v.II+c>0 if test in ['flat_tail','slow_tail','plateau'] else v.IIb>0
            checks[name+'_'+test]=m&flag
        # Two-family support instead of forcing a subtype when both are plausible.
        high=(v.II+c>0)&(v.IIb>0)
        for tag,support in [('both',high),('early',high&(f.arn_first>0)),('shock',high&(old.shock>0)),
                           ('timing',high&(f.rise_shift>0)),('line',high&(f.sed_IIb_preference>0))]:
            checks[name+'_hydrogen_'+tag]=support
    return pd.DataFrame(checks,index=a.index)

def screen():
    d,r=read()
    s,x=prior_scores(d.index)
    q=multi(r,s,x)
    keep=q.queue_add_multi&~(secondary(s,x)&r.panel_queue)
    signals=conflicts(r,s,x)
    rows=[]
    for key,conflict in signals.items():
        k=keep&~(conflict&r.panel_queue)
        rows.append(dict(arm=key,**decision(d,k)))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'common_hydrogen.csv',index=False)
    print('Secondary',decision(d,keep))
    print(z[z.retained.eq(65)&z.fp.lt(23)][['arm','tp','fp','Ia','IIb','II_other']].to_string(index=False))
    signals.to_parquet(OUT/'common_hydrogen.parquet')
if __name__=='__main__':
    with threadpool_limits(limits=1):screen()

