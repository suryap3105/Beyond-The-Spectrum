"""Check consistent competing-class support across physical fits and classifiers."""
from extend_policy import *

def evidence(old,a,b,x,prior):
    # Equal prior odds, original population odds and square-root prior costs.
    ia=np.log(prior[0]/prior[-1])
    ii=np.log(prior[1]/prior[-1])
    out={}
    for kind,q,other,s in [('Ia',a.Ia,b.Ia,ia),('IIb',a.IIb,b.IIb,0.),('II',a.II,b.II,ii)]:
        if kind=='Ia':
            tests={'light':x.ia_fit_cost<.7,'closure':x['ia_closure_0.4']<2,
                   'red':x.ia_secondary_residual<.5,'template':x.sed_Ia_preference>0,
                   'independent':old.ia_log_odds>1,'unassisted':old.expert_free<1,
                   'dual':(x.ia_fit_cost<.7)&(x['ia_closure_0.4']<2)}
        elif kind=='IIb':
            tests={'early':x.arn_first>0,'cool':old.shock>.01,'template':x.sed_IIb_preference>0,
                   'line':x.sed_line_contrast>0,'independent':old.risk_fixed>.1,
                   'excess':(old.shock>.01)&(x.arn_first>0),
                   'dual':(old.shock>0)&(x.sed_IIb_preference>0)}
        else:
            tests={'plateau':x.arn_plateau_logratio>0,'template':x.sed_II_preference>0,
                   'independent':old.ii_log_odds>1,'weak':old.expert_fixed<1}
        tests.update(weak_prior=old.auto_score<1,weak_fixed=old.expert_fixed<1,
                     disagreement=(old.expert_fixed<1)&(old.expert_free<1),all=np.ones(len(x),bool))
        for mode,score in [('fixed',q),('cross',(q+other)/2),('agree',np.minimum(q,other)),
                           ('linear',a[kind+'_linear']),('trees',a[kind+'_trees'])]:
            levels={'cost':-.5*s,'population':-s} if kind!='IIb' else {'prior':0,'strong':np.log(1.5)}
            for level,value in levels.items():
                for tag,k in tests.items():
                    out['_'.join([kind,mode,level,tag])]=(score>value)&k
    return pd.DataFrame(out,index=a.index)

def examine():
    d,r=read()
    a,b=[load_test(k,d.index) for k in ['fixed','free']]
    x=pd.read_parquet(OUT/'physical_base_fixed.parquet').loc[d.index]
    masks=evidence(r,a,b,x,model('fixed')[2])
    masks.to_parquet(OUT/'agreement.parquet')
    rows=[]
    for key,flag in masks.items():
        k=r.panel_queue&~flag
        rows.append(dict(arm=key,kind=key.split('_')[0],**decision(d,k)))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'agreement.csv',index=False)
    print(z[(z.retained==65)&(z.tp==68)&(z.fp<46)].sort_values(['fp','IIb']).groupby('kind').head(10)[
            ['arm','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
    print('Recovery paths')
    for denom,v in [('fixed',a.cost),('free',b.cost),('both',np.sqrt(a.cost*b.cost)),('min',np.minimum(a.cost,b.cost))]:
        for other in ['panel_recovery','panel_union','automatic_panel_recovery']:
            for t in [1.,2.]:
                row=decision(d,r.panel_queue|(r[other]&(v>t)))
                print(denom,other,t,row['tp'],row['fp'])
if __name__=='__main__':examine()

