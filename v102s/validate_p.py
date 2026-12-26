"""Interpolation checks and historical availability. Never fit scales to the evaluation parent."""
from common_p import *
def hidden():
    h,_=cohort()
    a=pd.read_csv(R/'hidden_nights.csv')
    assert a.i.is_unique and (a.scale>0).all() and (a.error>0).all()
    obs=h.iloc[a.i]
    scarce=~obs.quality.values
    groups={'development':np.ones(len(a),bool),'sparse':scarce,'well':~scarce,'sparse_between':scarce&a.interior.values,
            'sparse_edge':scarce&~a.interior.values,'sparse_limits':scarce&(a.nlimit.values>0),'sparse_no_limits':scarce&(a.nlimit.values==0),
            'sparse_main':scarce&(a.i.values<MAIN),'sparse_outside':scarce&(a.i.values>=MAIN),
            'sparse_Ibc':scarce&obs.truth.eq('Ibc').values}
    error=(a.censored-a.observed).abs()/np.hypot(a.sigma,a.error)
    a['ratio']=error
    a['q68']=np.nan;a['q90']=np.nan
    for k in range(5):
        tr,_,_,ix=roles(h,k)
        for flag in [True,False]:
            train=a.i.isin(tr)&(scarce==flag)
            test=a.i.isin(ix)&(scarce==flag)
            for key,p in [('q68',.68),('q90',.90)]:
                a.loc[test,key]=np.sort(error[train])[int(np.ceil((train.sum()+1)*p))-1]
    for k in range(5):
        tr,_,_,ix=roles(h,k)
        for flag in [True,False]:
            for interior in [True,False]:
                cell=(scarce==flag)&(a.interior.values==interior)
                train=a.i.isin(tr)&cell;test=a.i.isin(ix)&cell
                assert train.sum()>100
                for key,p in [('local68',.68),('local90',.90)]:
                    a.loc[test,key]=np.sort(error[train])[int(np.ceil((train.sum()+1)*p))-1]
    assert a.local90.notna().all()
    assert a.q68.notna().all() and a.q90.notna().all()
    dump(a,'interval_check')
    rows=[]
    for label,mask in groups.items():
        u=a[mask]
        rng=np.random.default_rng(102555)
        ix=rng.integers(len(u),size=(1000,len(u)),dtype=np.int32)
        for name in ['nearest','linear','unbounded','censored']:
            err=(u[name]-u.observed).abs()
            val=err/u.scale
            dif=val.values[ix]-(abs(u.linear-u.observed)/u.scale).values[ix]
            l,r=np.quantile(dif.mean(1),[.025,.975])
            rows.append(dict(group=label,method=name,n=len(u),median=np.median(val),mean=val.mean(),median_noise=np.median(err/u.error),
                mean_delta=val.mean()-(abs(u.linear-u.observed)/u.scale).mean(),lo=l,hi=r,
                raw_one_sigma=(u.ratio<=1).mean() if name=='censored' else np.nan,
                coverage68=(u.ratio<=u.q68).mean() if name=='censored' else np.nan,
                edge_adjusted68=(u.ratio<=u.local68).mean() if name=='censored' else np.nan,
                edge_adjusted90=(u.ratio<=u.local90).mean() if name=='censored' else np.nan,
                coverage90=(u.ratio<=u.q90).mean() if name=='censored' else np.nan))
    out=pd.DataFrame(rows)
    dump(out,'reconstruction')
    print(out.query("group in ['sparse','sparse_between','sparse_edge','sparse_Ibc'] and method!='nearest'").round(4).to_string(index=False))
def availability():
    h,z=cohort()
    b=np.load(R/'base.npz');p=np.load(R/'main.npz')
    a=df(R/'hosts.csv')
    assert np.array_equal(a.index,b['ids'])
    g=df(R/'censored.csv.gz')
    trigger=b['trig']
    used=a.accepted&(a.release_bound<trigger)&b['ok']
    data=pd.DataFrame(dict(object_id=a.index,cohort=a.cohort,source=np.r_[h.source,np.repeat('archive',len(z))],
                    sparse=~np.r_[h.quality,z.Q_D],ok=b['ok'],limits=p['counts'][:,:2].sum(1),trigger=trigger,
                    pre_only=p['counts'][:,:2].sum(1)>0,spec=used&a.spec_z.notna(),photo=used&a.z.notna()&a.spec_z.isna(),
                    spec_z=a.spec_z.where(used),sigma_z=a.spec_e.where(used),offset=a.sep.where(used),assoc_weight=a.assoc_weight.where(used),
                    color=g.color.notna(),slope=g.dm15r.notna(),resolved=g.ess.ge(5),narrow_age=g.u_age.le(7),
                    receipt=a.association_receipt_mjd,live=False))
    assert data.receipt.isna().all() and not data.live.any()
    dump(data,'availability')
    s=data.groupby(['source','sparse']).agg(n=('ok','size'),**{k:(k,'sum') for k in ['ok','limits','pre_only','spec','photo','color','slope','resolved','narrow_age','live']})
    dump(s.reset_index(),'support')
    print(s.to_string())
if __name__=='__main__':
    hidden()
    if (R/'galaxies.done').exists():availability()
