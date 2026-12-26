"""Only historical photometry is passed to the model. Separate train-only evidence."""
from pathlib import Path
import gzip, hashlib, json, sys
import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

D = Path(__file__).resolve().parent
R = D.parent
Q = R/'v10_qml'
E = R/'v101_102e/results'
H, J, K, L = [R/('v101_102'+s) for s in 'hjkl']
C = R/'v101_102c/results'
PLAN = json.loads((D/'protocol.json').read_text())
sys.path.insert(0, str(Q))
from fit import roster, roles, thresholds


def xyz(t):
    r, d = np.deg2rad(t[['ra','dec']].values.T)
    return np.c_[np.cos(r)*np.cos(d), np.sin(r)*np.cos(d), np.sin(d)]


def supplement(h, out):
    a = pd.read_csv(E/'reserve_train.csv').set_index('object_id')
    assert (a.role.eq('train') & ~a.prior & ~a.identity_conflict & ~a.used_in_fit &
            a.supported & ~a.multi_id & ~a.V11_eligible).all()
    dropped = (a.reference_class == 'Ibc') & ~a.spectral_report
    a[dropped].to_csv(out/'excluded_weak_ibc.csv')
    a = a[~dropped].copy()
    a['strict'] = a.dated_spec & a.spectral_report
    a['provenance'] = a.url.fillna(a.registry_url)
    b = pd.read_csv(H/'supplement.csv').query("status=='train'").set_index('id')
    ev = pd.read_csv(H/'evidence.csv').set_index('id').loc[b.index]
    assert (b.eligible & ~b.prior & b.concordant & ~b.multi_id & ~b.V11_eligible).all()
    assert ev.obs.notna().all() and ev.type.equals(b.reg_type)
    b = b.assign(type=b.reg_type, strict=True, reference_class='Ibc', provenance=ev.url,
                 evidence=ev.evidence, obs=ev.obs)
    c = pd.read_csv(J/'training.csv').set_index('oid')
    reg = pd.read_csv(J/'registry.csv').set_index('oid').loc[c.index]
    assert (c.admitted & ~c.V11_eligible & c.role.eq('training_control') & ~reg.prior &
            ~reg.multi_id & reg.consistent & c.subtype.eq('SN Ia') & c.spec_mjd.notna()).all()
    c = c.assign(ra=reg.ra, dec=reg.dec, type=c.subtype, strict=True, reference_class='Ia',
                 provenance=c.source, evidence='WISeREP', alias_list=reg.alias_list, obs=c.spec_mjd)
    fields = ['parent','type','reference_class','ra','dec','alias_list','trigger','obs',
              'strict','evidence','provenance']
    u = pd.concat([z[fields] for z in [a,b,c]])
    u.index.name = 'oid'
    assert len(u)==121 and u.strict.sum()==10 and u.parent.is_unique and u.index.is_unique
    # Check identifiers against the other roles without reading any of their labels.
    opponents = pd.concat([h[['parent','ra','dec']], *[pd.read_csv(E/f'reserve_{s}.csv',
        usecols=['object_id','parent','ra','dec'],index_col='object_id') for s in ('cal','cut','test')]])
    assert set(u.parent).isdisjoint(opponents.parent) and set(u.index).isdisjoint(opponents.index)
    seen = set(opponents.index)
    for oid, aliases in u.alias_list.items():
        keys = {s for s in aliases.split('|') if s.startswith('ZTF')} | {oid}
        assert not seen.intersection(keys)
        seen.update(keys)
    u['nearest_arcsec'] = np.rad2deg(2*np.arcsin(np.minimum(
        cKDTree(xyz(opponents)).query(xyz(u))[0], cKDTree(xyz(u)).query(xyz(u),2)[0][:,1])/2))*3600
    assert u.nearest_arcsec.min()>3
    hist = joblib.load(E/'histories.joblib')
    sn = np.load(H/'supplement.npz')
    f = pd.read_csv(J/'measurements.csv').query('direct')
    data = {o:hist[o]['direct'] for o in a.index}
    data.update({o:sn[o] for o in b.index})
    data.update({o:f[f.oid==o][['mjd','band','flux','err']].values for o in c.index})
    for o, d in data.items():
        d = d[d[:,0].argsort(kind='stable')]
        t = d[:,0] - u.at[o,'trigger']
        data[o] = d[(t>=-1e-5)&(t<=90)]
        assert usable(data[o]) and np.isfinite(data[o]).all() and data[o].shape[1]==4
    u['direct'] = [len(data[o]) for o in u.index]
    u.to_csv(out/'training.csv')
    return u, data


def usable(d):
    return len(np.unique(np.floor(d[d[:,2]>=3*d[:,3],0])))>=2


def archive(h,out):
    frames = []
    paths = sorted((D/'archive').glob('*.csv.gz'))
    assert len(paths)==26
    for path in paths:
        meta = json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()==meta['sha256']
        start = int(path.name[1:5])
        assert all("'"+oid+"'" in meta['query'] for oid in sorted(h.index)[start:start+180])
        x = pd.read_csv(path)
        assert len(x)==meta['rows'] and x.oid.isin(h.index).all()
        if len(x):
            frames.append(x)
    f = pd.concat(frames).join(h[['parent','trigger','quality']],on='oid')
    f['age'] = f.mjd-f.trigger
    f['ok'] = (f.isdiffpos==1)&(f.rb>=.55)&~f.dubious&f.sigmapsf.between(.00001,.362)&f.magpsf.between(0,40)
    q = f[f.age.between(0,90)]
    q.to_csv(out/'i_in_window.csv',index=False)
    print('i-band raw, in period, pass, sparse pass',len(f),len(q),q.ok.sum(),(~q.quality&q.ok).sum())


def schedule(a, arm):
    """Examine time and filter only before spending a slot. No knowledge of success."""
    s = [0]
    starts = {(int(a[0,0]), a[0,1])}
    good = [a[0,:4]]
    first = None
    for i in range(1,len(a)):
        t, b = a[i,:2]
        if t-a[0,0]>90 or len(s)==7:
            break
        if (int(t),b) in starts:
            continue
        recent = good[-1]
        if b==recent[1] and t-recent[0]<1.5:
            continue
        if len(set(int(r[0]) for r in good))>=2:
            if first is not None and t-first<4:
                continue
            if arm=='decline' and len(s)>=4 and t-a[0,0]<15:
                continue
        s.append(i)
        starts.add((int(t),b))
        _,_,f,e,delay = a[i]
        if not delay and f>=3*e:
            if first is None and any(b!=q[1] and t-q[0]<=1 and
                    1.086*np.hypot(e/f,q[3]/q[2])<=.25 for q in good):
                first = t
            good.append(a[i,:4])
    return np.array(s)


def histories(h,sp,out):
    v = joblib.load(J/'views.joblib')
    streams = joblib.load(C/'streams.joblib')
    t = pd.read_csv(C/'timed_events.csv')
    costs = {o:g.sort_values('index').cost.to_numpy() for o,g in t.groupby('object_id')}
    visits = pd.read_csv(K/'visits.csv').query("arm=='H'").set_index('oid')
    rows, data = [], {}
    for oid, sparse in zip(h.index,sp):
        data[oid] = dict(H=v[oid]['H'])
        if not sparse:
            data[oid]['all90'] = v[oid]['dense']
            data[oid]['all30'] = v[oid]['dense'][v[oid]['dense'][:,0]-v[oid]['dense'][0,0]<=30]
            continue
        a = streams[oid][0]
        assert np.all(np.diff(a[:,0])>=0) and len(costs[oid])==len(a)
        base = np.fromstring(visits.at[oid,'selected'],dtype=int,sep=' ')
        for arm in PLAN['arms']:
            if arm in ('H','direct'):
                s = base
            elif arm.startswith('all'):
                s = np.flatnonzero(a[:,0]-a[0,0]<=float(arm[3:]))
            else:
                s = schedule(a,arm)
            assert s[0]==0 and (len(s)<=7 or arm.startswith('all'))
            q = a[s]
            ok = np.isfinite(q[:,2])
            if arm!='H':
                ok &= q[:,4]==0
            d = q[ok,:4]
            if arm=='H':
                np.testing.assert_allclose(d,v[oid]['H'])
            data[oid][arm] = d
            sec = costs[oid][s[1:]]
            rows.append(dict(oid=oid,arm=arm,selected=' '.join(map(str,s)),attempts=len(s),
                 measured=len(d),failed=len(q)-len(d),elapsed=q[-1,0]-q[0,0],usable=usable(d),
                 known_sec=np.nansum(sec),unknown_sec=np.isnan(sec).sum(),seconds=sec.sum()))
    pd.DataFrame(rows).to_csv(out/'visits.csv',index=False)
    return data
