"""Post-selection timing stress. Never choose dates, candidates or cutoffs from spectrum dates."""
import numpy as np
import pandas as pd
import joblib
from sample import D,C,roles,usable,PLAN
from policies import read
from light import shape
from extend import constraints
from learn import classifier

DAYS = (7,14,21,30,60,90)


def timeline(out,dest):
    dest.mkdir(exist_ok=True)
    h,Y,sp,_,ids,m = read(out)
    g = pd.read_csv(out/'constrained.csv').query("arm=='all90'").set_index('oid').loc[h.index]
    g = g.drop(columns=['arm','usable']).fillna(-999)
    x = g.to_numpy(float)
    streams = joblib.load(C/'streams.joblib')
    views = []
    for oid in ids:
        a,l = streams[oid]
        direct = a[(a[:,4]==0)&np.isfinite(a[:,2]),:4]
        cache = {}
        for day in DAYS:
            d = direct[direct[:,0]-a[0,0]<=day]
            if len(d) not in cache:
                cache[len(d)] = dict(**shape(d),**constraints(d,l))
            views.append(dict(oid=oid,day=day,last=d[-1,0]-d[0,0],usable=usable(d),**cache[len(d)]))
    v = pd.DataFrame(views)
    xs = v.reindex(columns=g.columns).fillna(-999).to_numpy()
    np.testing.assert_allclose(xs[v.day==90],x[sp],rtol=2.e-8,atol=1.e-8)
    margin = np.full(len(v),np.nan)
    cut = pd.read_csv(out/'extension_fits.csv').query("key=='bound_all90'").set_index('fold').top
    for k in range(5):
        tr,cal,_,test = roles(k,h)
        ca = cal[sp[cal]]
        rows = np.flatnonzero(v.oid.isin(h.index[test]))
        s = classifier(x[tr],Y[tr],np.vstack([x[ca],xs[rows]]),PLAN['seed']+19*k)
        c = s[:len(ca)]
        margin[rows] = ((s[len(ca):]-c.mean(0))/np.maximum(c.std(0),.05)).min(1)-cut[k]
    assert np.isfinite(margin).all()
    v['distance_to_cut'] = margin
    v['above'] = (margin>0)&v.usable
    wide = v.pivot(index='oid',columns='day',values='above').loc[ids]
    hcall = m['H'][:,3]==2
    np.testing.assert_array_equal(wide[90],np.load(out/'constrained.npz')['bound_all90'][:,1]>0)
    # Only now attach spectrum observation times and labels, strictly for auditing.
    t = pd.read_csv(out/'events.csv',index_col='oid').loc[ids]
    p = h.loc[ids]
    ibc = Y[sp]==2
    obs,log = p.spec_obs-p.trigger,p.spec_record-p.trigger
    r = pd.DataFrame(dict(parent=p.parent,ibc=ibc,target=t.target,H=hcall,
         H_end=t.H_elapsed,observation_day=obs,record_day=log))
    for name,col in [('H',t.H_elapsed),('all90',t.all90_elapsed)]:
        r[name+'_before_spectrum'] = (col<obs).where(obs.notna())
    r['first_cross'] = wide.idxmax(axis=1).where(wide.any(axis=1))
    r['last_data'] = v[v.day==90].set_index('oid')['last']
    rows = []
    for day in DAYS:
        r['margin_'+str(day)] = v[v.day==day].set_index('oid').distance_to_cut
        for rule,which in [('once',wide[day]),('ever',wide.loc[:,:day].any(axis=1))]:
            add = ~hcall & which
            rows.append(dict(day=day,rule=rule,added=add.sum(),new_ibc=sum(add&ibc),
                new_fp=sum(add&~ibc),target=sum(add&t.target),targets=' '.join(p.parent[add&t.target]),
                pre_obs_target=sum(add&t.target&((day if rule=='once' else r.first_cross)<obs))))
    r.index.name = 'oid'
    r.to_csv(dest/'chronology.csv')
    cols = ['parent','subtype','group','decision','barrier','p_Ia','p_II','p_Ibc','cut',
            'H_false_at_score','H_measured','H_precise','H_rate','n_Ia','n_II','n_Ibc',
            'observation_test','plus4_received','all90_measured','all90_precise',
            'all90_rate','bound90_new','bound90_votes','review_consensus__42','review_consensus__100']
    brief = t.loc[t.target,cols].join(r[['observation_day','first_cross','last_data','margin_90']])
    brief.index.name = 'oid'
    brief.sort_values(['observation_test','parent']).to_csv(dest/'actions52.csv',float_format='%.6g')
    pd.DataFrame(rows).to_csv(dest/'prefixes.csv',index=False)
    v[['oid','day','last','n','usable','distance_to_cut','above']].to_csv(dest/'margin.csv',index=False)


if __name__=='__main__':
    timeline(D/'results',D/'timing')
