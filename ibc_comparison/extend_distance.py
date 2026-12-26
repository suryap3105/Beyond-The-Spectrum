"""Check if independent fitted distances and repeated Type II evidence corroborate each other."""
from extend_stability import *
from precision_data import bank

def support(r,s,x,v):
    a=x['fixed']
    b=x['free']
    pri=model('fixed')[2]
    checks={}
    for name in ['fixed','no_ia','no_aug']:
        agreement=v[name+'_II'].ge(.75)
        factors={
            'unassisted':s['free'].II+.5*np.log(pri[1]/pri[-1])>0,
            'spectral':a.sed_II_preference>b.sed_II_preference,
            'plateau':a.plateau_loss<b.plateau_loss,
            'radio':a.arn_loss>b.arn_loss,
            'early':a.plateau_first.abs()<a.arn_first.abs(),
            'late':a.plateau_last.abs()<a.arn_last.abs(),
            'cooling':a.cool_gain>b.cool_gain,
            'decline':a.plateau_fade<1.,
            'early_colour':a.ia_b0_0>a.ia_b1_0,
            'weak':r.expert_free<1,
            'weak_fixed':r.expert_fixed<1}
        for tag,z in factors.items():checks[name+'_'+tag]=agreement&z
    return pd.DataFrame(checks,index=r.index)
def redshift_check(free,z):
    offsets={}
    for k in ['arn','plateau','cool','salt']:
        offsets[k]=np.abs(np.log(free['free_'+k+'_z']/z))
    return pd.DataFrame(offsets,index=free.index)

def main():
    d,r=read()
    s,x=prior_scores(d.index)
    v=pd.read_parquet(OUT/'stability.parquet').loc[d.index]
    q=panels(r,s,x)
    base=q.queue_primary&~(r.panel_queue&v.no_ia_II.ge(.75)&x['fixed'].sed_IIb_preference.gt(0))
    f=support(r,s,x,v)
    dist=redshift_check(bank(d.index),d.catalog)
    for tag in ['fixed','no_ia','no_aug']:
        for label in ['plateau','cool']:
            f[tag+'_'+label+'_z']=v[tag+'_II'].ge(.75)&(dist[label]<dist.arn)
            f[tag+'_'+label+'_z_both']=v[tag+'_II'].ge(.75)&(dist[label]<dist.arn)&(dist[label]<dist.salt)
    rows=[]
    for key,flag in f.items():
        rows.append(dict(arm=key,**decision(d,base&~(flag&r.panel_queue))))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'corroboration.csv',index=False)
    print(t[t.retained.eq(65)&t.fp.lt(21)][['arm','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

