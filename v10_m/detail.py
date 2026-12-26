"""Post-fit neighborhood checks, actual follow-up receipts and paired uncertainty."""
import numpy as np
import pandas as pd
from sample import roles,PLAN
from policies import read
from report import aligned
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def paired(out,y,m):
    # Same scored parents within a contrast. Resampling excludes training uncertainty.
    rng = np.random.default_rng(PLAN['seed'])
    w = np.ones((PLAN['bootstrap']+1,len(y)),np.int16)
    for c in range(3):
        idx = np.flatnonzero(y==c)
        w[1:,idx] = rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),len(w)-1)
    rows = []
    def stats(s,idx):
        i = idx[np.argsort(-s[idx],kind='stable')]
        last = np.r_[np.diff(s[i])!=0,True]
        t = y[i]==2
        val = []
        for b in np.array_split(w,24):
            a = b[:,i]
            n = np.cumsum(a,1)[:,last]
            tp = np.cumsum(a*t,1)[:,last]
            fp = n-tp
            ap = (np.diff(tp,axis=1,prepend=0)*tp/np.maximum(n,1)).sum(1)/tp[:,-1]
            low = np.where(fp*50<=fp[:, -1:],tp,0).max(1)/tp[:,-1]
            loss = (a@((t-s[i])**2))/n[:,-1]
            val.append(np.c_[ap,low,loss])
        return np.vstack(val)
    for a,b in [('expanded','native'),('expanded','H'),('spectra','native'),
                ('hybrid_all90','H'),('hybrid_all90','control_all90'),('shape_pair4','shape_direct'),
                ('shape_decline','shape_direct'),('q_ring','q_rbf'),('q_ring','q_product'),
                ('q_ring','q_fixed'),('q_ring','H')]:
        i = np.flatnonzero(np.isfinite(m[a][:,2])&np.isfinite(m[b][:,2]))
        v = stats(m[a][:,2],i)-stats(m[b][:,2],i)
        for key,delta in zip(['AP','low','Brier'],v.T):
            lo,hi = np.quantile(delta[1:],[.025,.975])
            rows.append(dict(a=a,b=b,n=len(i),metric=key,delta=delta[0],lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(out/'paired.csv',index=False)


def detail(out):
    h,Y,sp,_,ids,m = read(out)
    y = Y[sp]
    paired(out,y,m)
    case = pd.read_csv(out/'events.csv',index_col='oid').loc[ids]
    visits = pd.read_csv(out/'follow_cost.csv',index_col='oid').loc[ids]
    z = pd.read_csv(out/'constrained.csv')
    v = {arm:g.set_index('oid') for arm,g in z.groupby('arm')}
    for arm in v:
        for f in ('rate','precise','usable','bound_age','bound_age_sd','bound_decay',
                  'bound_decay_sd','penalty','nlim','tight'):
            case[arm+'_fit_'+f] = v[arm].loc[ids,f]
    scores = aligned(out/'constrained.npz',ids)
    for tag in scores.files[1:]:
        a = scores[tag]
        case[tag+'_margin'] = np.where(a[:,3]==1,a[:,0],np.nan)
    for key in ('attempts','received','cost','unknown'):
        case['plus4_'+key] = visits[key]
    receipts = []
    for name in ['consensus__42','follow__42','consensus__100','follow__100','all','target']:
        sel = (case['review_'+name]>0 if '__' in name else (case.target if name=='target' else case.fold>=0))
        for part,b in [('all',sel),('52',sel&case.target)]:
            d = case[b]
            receipts.append(dict(policy=name,part=part,n=len(d),ibc=sum(y[b]==2),
                attempts=d.plus4_attempts.sum(),success=d.plus4_received.sum(),
                cost_known=d.plus4_cost.sum(),unknown=d.plus4_unknown.sum(),
                any_new=(d.plus4_received>0).sum(),new_pair=sum((d.H_precise==0)&(d.plus4_fit_precise>0)),
                new_rate=sum((d.H_rate==0)&(d.plus4_fit_rate>0)),
                advanced=sum(d.bound_plus4_margin>d.bound_H_margin)))
    pd.DataFrame(receipts).to_csv(out/'receipts.csv',index=False)
    # Local analogues are diagnostic only. Use distinct native training parents in H-budget views.
    cols = ['n','span','nights','snr','frac_g','peak','rel_start','rel_end','noise','g_slope','r_slope',
            'color','err','dc_rate','g_rise','r_rise','g_fade','r_fade']
    records = []
    for k in range(5):
        tr = roles(k,h)[0]
        x = v['H'].loc[h.index,cols].to_numpy()
        a = SimpleImputer(strategy='median',add_indicator=True).fit(x[tr]).transform(x)
        a = StandardScaler().fit(a[tr]).transform(a).clip(-4,4)
        for i in np.flatnonzero((h.fold==k)&sp):
            dist = np.sqrt(np.sum((a[tr]-a[i])**2,axis=1))
            order = np.argsort(dist,kind='stable')[:10]
            ix = tr[order]
            counts = np.bincount(Y[ix],minlength=3)
            records.append(dict(oid=h.index[i],nearest=h.parent.iloc[ix[0]],distance=dist[order[0]],
                         n_Ia=counts[0],n_II=counts[1],n_Ibc=counts[2],
                         neighbors=' '.join(h.parent.iloc[ix])))
    case = case.join(pd.DataFrame(records).set_index('oid'))
    # Report confirmed blind spots without prescribing a class from the nearest parent.
    assert (case.n_Ia+case.n_II+case.n_Ibc==10).all()
    case.to_csv(out/'events.csv')
    case[case.target].sort_values(['group','parent']).to_csv(out/'remaining52.csv')
    s = case[case.target].copy()
    s['no_ibc'] = s.n_Ibc==0
    s['all_ia'] = s.n_Ia==10
    s['more'] = s.all90_measured>s.H_measured
    s['rank_better'] = s.hybrid_all90_rank<s.H_rank
    s['high_ia'] = s.p_Ia>=.8
    s['low_ibc'] = s.p_Ibc<.1
    s['over_100'] = s.H_false_at_score>100
    s['under_12'] = s.H_false_at_score<=12
    s['gate'] = s.expanded_weak
    s['any_rule'] = s.automatic_rules.notna()
    s['net_rule'] = s.net_ok_rules.notna()
    tables = []
    for field in ('group','subtype','barrier','fold','observation_test','gate'):
        for g,t in s.groupby(field):
            row = dict(by=field,group=g,n=len(t),p_Ia=t.p_Ia.median() if t.p_Ia.notna().any() else np.nan,
                       p_Ibc=t.p_Ibc.median() if t.p_Ibc.notna().any() else np.nan,span=t.span.median())
            row.update({c:t[c].sum() for c in ['no_ibc','all_ia','more','rank_better','high_ia',
                       'low_ibc','over_100','under_12','any_rule','net_rule','H_rate','all90_rate']})
            tables.append(row)
    pd.DataFrame(tables).to_csv(out/'strata.csv',index=False)
