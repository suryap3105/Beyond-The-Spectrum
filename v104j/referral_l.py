"""Post hoc audit. Separate potential additional referrals from the main probability queue."""
from policy_l import *
from scipy.special import entr
def main():
    h,y,sp,ref,z,ix,d=hostfree();p=h[sp];t=y[sp];m=len(t);ids=p.index.to_numpy(str);f=p.fold.to_numpy()
    vols=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    Q=np.load(D/'pred.npz');stand=Q['H__control']
    tags=p.subtype.to_numpy();ord0=np.isin(tags,['SN Ib','SN Ic']);assert sum(ord0&(t!=2))==0
    rate=d['H'].loc[p.index].rate_any.to_numpy()
    rows=[];slices=[];impact=[];baseline=stand[:,3]==2;units=[]
    for name in ['control','compact',PRIMARY,'seed913','flat','hier','10011','01011','00111','11110']:
        w=Q['H__'+name];ok=w[:,3]>=0;v=w[:,2];alert=w[:,3]==2;ibc=t==2
        sel=lambda score,allowed:np.concatenate([queue(np.where((f==k)&allowed,score,np.nan),ids,vols[k]) for k in range(5)])
        ranked=sel(v,ok)
        for group,u in [('ordinary',ord0),('all',ibc)]+[(s,tags==s) for s in np.unique(tags[ibc])]:
            assert (t[u]==2).all()
            pool=ok&((~ibc)|u)
            slices.append(dict(model=name,subtype=group,n=sum(u),scored=sum(ok&u),rate=sum(u&rate),recovered=sum(alert&u),
                               added=sum(alert&~baseline&u),lost=sum(~alert&baseline&u),miss_Ia=sum(u&(w[:,3]==0)),miss_II=sum(u&(w[:,3]==1)),
                               review=sum(u[ranked]),AP_vs_all_neg=average_precision_score(ibc[pool],v[pool]) if np.any(u&pool) else np.nan))
        for policy,allowed in [('after_control',ok&~baseline),('after_own',ok&~alert)]:
            for method,score in [('p_Ibc',v),('entropy',entr(w[:,:3]).sum(1)),('binary',-abs(v-.5)),('margin',-abs(v-np.max(w[:,:2],axis=1)))]:
                selected=sel(score,allowed)
                assert len(set(selected))==21 and allowed[selected].all()
                rows.append(dict(model=name,excluded=policy,method=method,volume=len(selected),unalerted=sum(ibc[selected]),ordinary=sum(ord0[selected]),no_rate_Ibc=sum((~rate&ibc)[selected])))
                if name in ('control','compact',PRIMARY):
                    units.extend(dict(model=name,excluded=policy,method=method,oid=ids[i],fold=f[i],truth=F.cls[t[i]],subtype=tags[i]) for i in selected)
        # Recompute the impact of a single head from event-level omissions for the full rule.
        if name==PRIMARY:
            for key in ['01111','10111','11011','11101','11110']+['minus_'+g for g in channels]:
                old=Q['H__'+key];r=old[:,3]==2
                impact.append(dict(disabled=key,alerts=sum(r),gained=sum(alert&~r&ibc),lost=sum(~alert&r&ibc),
                                   gain_fp=sum(alert&~r&~ibc),lost_fp=sum(~alert&r&~ibc),net_ordinary=sum(ord0&alert)-sum(ord0&r)))
    table(rows,'additional_review');table(units,'referrals');table(impact,'impact')
    a=table(slices,'subtypes')
    print(a[a.model.isin(['control',PRIMARY,'compact'])].iloc[:,:11].to_string(index=False))
if __name__=='__main__':main()
