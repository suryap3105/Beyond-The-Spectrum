"""Check whether an independent measurement supports the competing subtype prediction."""
from extend_decisions import *

TAGS=['fixed','free','no_flux','no_ia','no_aug','no_lines']
def multi(old,s,x):
    prior=model('fixed')[2]
    h={key:decide(old,s[key],s['free'],x[config(key)],prior) for key in TAGS if key!='free'}
    base=h['fixed']
    ia=h['no_flux'].ia_warning
    ib=h['no_ia'].iib_warning
    warnings=ia|ib
    out=base.copy()
    out['extra_ia']=ia
    out['extra_iib']=ib
    out['auto_multi']=base.automatic&~warnings
    if 'panel_queue' in old:
        for key in ['queue_add','queue_strict','queue_extended']:
            out[key+'_multi']=base[key]&~(warnings&old.panel_queue)
        out['queue_all_views']=out.queue_add_multi&~((h['no_lines'].ia_warning|h['no_aug'].ia_warning)&old.panel_queue)
        out['queue_no_flux']=base.queue_add&~(ia&old.panel_queue)
    return out

def validate_support(old,s,x):
    # Compare tests built from cost ratios and physical plausibility, separately by class.
    a=s['fixed']
    b=s['free']
    h=x['fixed']
    prior=model('fixed')[2]
    out={}
    for kind,num in [('II',1),('Ia',0),('IIb',2)]:
        if kind=='II':
            extra={'plateau':h.sed_II_preference>0,'class_odds':old.ii_log_odds>0,
                     'decline':h.ia_b1_55>.3,'decline2':h.ia_fade1<.3,
                     'better_than_salt':h.plateau_loss<h.salt_loss}
        if kind=='Ia':
            extra={'standard':h['ia_closure_0.4']<2.,'red':h.ia_secondary_residual<.5,
                   'knee':h.sed_shoulder>0,'light':h.ia_fit_cost<.7,
                   'agreement':(h['ia_closure_0.4']<2.)&(h.ia_fit_cost<.7),
                   'class_odds':old.ia_log_odds>0}
        if kind=='IIb':
            extra={'shock':old.shock>.03,'early':h.arn_first>0,
                  'timing':h.rise_shift>1.,'template':h.sed_IIb_preference>0,
                  'hydrogen':h.sed_line_contrast>0,'early_shock':(old.shock>.03)&(h.arn_first>0)}
        odds=np.log(prior[num]/prior[-1]) if num!=2 else 0.
        for name,frame in s.items():
            hit=frame[kind]+.5*odds>0.
            for test,corroborated in extra.items():
                out['_'.join([kind,name,test])]=hit&corroborated
        ratio=a[kind]+odds
        for test,corroborated in extra.items():
            out[kind+'_both_'+test]=(np.minimum(ratio,b[kind]+odds)>0)&corroborated
    return pd.DataFrame(out,index=a.index)

def prior_scores(index):
    s={key:load_test(key,index) for key in TAGS}
    x={key:pd.read_parquet(OUT/f'physical_base_{key}.parquet').loc[index] for key in ['fixed','free','plain']}
    return s,x

def main():
    d,r=read()
    s,x=prior_scores(d.index)
    q=multi(r,s,x)
    print(summary(d,r,q).query("group=='all'")[['arm','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
    a=validate_support(r,s,x)
    rows=[]
    for key,conflict in a.items():
        keep=q.queue_add_multi&~(conflict&r.panel_queue)
        rows.append(dict(arm=key,**decision(d,keep)))
    rows=pd.DataFrame(rows)
    rows.to_csv(OUT/'physical_vetoes.csv',index=False)
    a.to_parquet(OUT/'physical_vetoes.parquet')
    print(rows.loc[rows.tp.ge(70)&rows.retained.eq(65)&rows.fp.lt(25),['arm','tp','fp','Ia','IIb','II_other']].to_string(index=False))
    print('added',d.loc[q.queue_add_multi&~r.panel_queue,'label'].to_dict())
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

