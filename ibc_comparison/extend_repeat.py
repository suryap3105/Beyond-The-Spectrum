"""Joint repeated-prediction and physical support checks on the previous reference queue."""
from extend_stability import *
def corroborate(old,x,v):
    checks={}
    for tag in ['fixed','no_ia','no_aug']:
        signals=dict(slow=x.ia_b1_55>.3,early=x.arn_first>0,
           template=x.sed_II_preference>0,chromatic=x.sed_line_contrast>0,
           shock=old.shock>0,alternative=old.ii_log_odds>0,
           ii_b=x.sed_IIb_preference>0,plateau=x.plateau_loss<x.salt_loss,
           fading=x.ia_fade1<.3)
        for label in ['II','IIb']:
            for level in [.75,1.]:
                for support,m in signals.items():
                    if label=='IIb' and support in ['slow','template','plateau','fading']:continue
                    checks[tag+'_'+label+'_'+str(level)+'_'+support]=m&v[tag+'_'+label].ge(level)
    return pd.DataFrame(checks,index=old.index)

def main():
    d,r=read()
    s,x=prior_scores(d.index)
    q=panels(r,s,x)
    v=pd.read_parquet(OUT/'stability.parquet').loc[d.index]
    flags=corroborate(r,x['fixed'],v)
    rows=[]
    for key,flag in flags.items():
        rows.append(dict(arm=key,**decision(d,q.queue_primary&~(flag&r.panel_queue))))
    a=pd.DataFrame(rows)
    a.to_csv(OUT/'stability_support.csv',index=False)
    print(a[a.retained.eq(65)&a.fp.lt(22)][['arm','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

