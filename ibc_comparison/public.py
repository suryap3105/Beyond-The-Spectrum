"""Binary experiment on archived Uzsoy & Villar fits. No joins to any other catalogue."""
from common import OUT, stats, paired, encode, fit_arm, SEEDS, np, pd
from benchmark import public_data as data
from features import transform
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import re


class Values(data.Ignored):
    def __setstate__(self, state):
        self.state = state


class Reader(data.ArchiveReader):
    def find_class(self, module, name):
        cls = super().find_class(module, name)
        if cls is data.reconstruct:
            return restore
        return Values if cls is data.Ignored else cls


def restore(cls, *args):
    if cls is Values:
        return Values()
    return data.reconstruct(cls, *args)


def column(sn, name):
    _, shape, dt, _, raw, *_ = sn.lc.state[0][name].state
    assert dt.kind in 'fU' and len(shape)==1
    return np.frombuffer(raw, dtype=dt).reshape(shape)


def read(case,metadata=False):
    rows, curves = {}, {}
    with data.archive(case) as z:
        for family in ['ia','ibc']:
            with z.open(family+'.npy') as f:
                assert np.lib.format.read_magic(f)==(1,0)
                shape, _, dtype=np.lib.format.read_array_header_1_0(f)
                records=Reader(f).load()
                assert shape==records.shape and dtype.hasobject
                for sn in records:
                    key=sn.name
                    assert key not in rows and re.fullmatch('ZTF[0-9]{2}[a-z]+', key)
                    assert (sn.true_class=='SN Ia')==(family=='ia')
                    a,b=sn.ia_fit,sn.ibc_fit
                    rows[key]=dict(year=2000+int(key[3:5]),y=int(family=='ibc'),
                        v=np.log10(b['vej']),ni=np.log10(b['fni']),mass=np.log10(b['mej']),
                        c=a['c'], stretch=a['x1'], ratio=np.log((a['chisq']+.01)/(b['chisq']+.01)),
                        salt=np.log1p(a['chisq']/max(1,a['ndof'])),
                        arnett=np.log1p(b['chisq']/max(1,b['ndof'])),
                        success=int(a['success'] and b['success']))
                    if metadata:
                        assert case=='spec' and np.allclose(column(sn,'zp'),25.)
                        rows[key].update(z=float(sn.true_redshift),ebv=float(a['mwebv']))
                    t,band,flux,err=[column(sn,k) for k in ['time','band','flux','fluxerr']]
                    assert set(band)=={'ztfg','ztfr'} and min(flux)>0 and min(err)>0
                    curves[key]=np.column_stack([t,band=='ztfr',flux,err])[np.argsort(t,kind='stable')]
    frame=pd.DataFrame.from_dict(rows,orient='index')
    assert np.isfinite(frame.to_numpy()).all()
    print(case,len(frame),frame.y.sum(), 'fit flag failures', (1-frame.success).sum(),flush=True)
    return frame,curves


def mixture(X,T):
    g=GaussianMixture(2,weights_init=[.5,.5],n_init=30,max_iter=200,tol=1e-7,
                      random_state=19).fit(X)
    assert g.converged_
    # Map the lower log nickel fraction to Ibc without using target labels.
    return g.predict_proba(T)[:,np.argmin(g.means_[:,1])]


def forest(X,T,y):
    return ExtraTreesClassifier(n_estimators=800,min_samples_leaf=3,
        random_state=19,n_jobs=2).fit(X,y).predict_proba(T)[:,1]


def run():
    banks={k:read(k) for k in ['spec','phot','none']}
    matched=sorted(set.intersection(*(set(d.index[d.year.between(2018,2023)]) for d,_ in banks.values())))
    d,lc=banks['spec']
    d=d.loc[matched]
    for f,c in banks.values():
        assert f.loc[matched,'y'].equals(d.y)
        assert all(np.array_equal(lc[k],c[k]) for k in matched)
    a=d.index[d.year<=2020]
    b=d.index[d.year>2020]
    assert not a.intersection(b).size
    print(d.groupby('year').y.agg(['size','sum']),flush=True)
    y=d.loc[a,'y']
    labels=y.map({1:'Ibc',0:'Ia'}).to_numpy()
    test=d.loc[b,['year','y']].copy()
    # Binary refit of OANet on archive visits, full time span to match the fits.
    tr=pd.DataFrame([v for k in a for v in transform(k,lc[k],True)])
    te=pd.DataFrame([transform(k,lc[k],False)[0] for k in b])
    probs={}
    for arm,cols in [('AugShape',('shape_',)),('AugJoint',('shape_','obs_')),('Observe',('obs_',))]:
        use=[k for k in tr if k.startswith(cols)]
        X,T=encode(tr[use],te[use])
        if arm=='Observe':
            probs[arm]=forest(X[::5],T,y)
        else:
            probs[arm]=np.mean([fit_arm(arm,s,X,labels.repeat(5),T) for s in SEEDS],axis=0)
    probs['OANet_binary']=(probs['AugShape']+probs['AugJoint'])/2
    scores,intervals,replay=[],[],[]
    for case,(full,_) in banks.items():
        for frac in np.linspace(.1,.5,9):
            pos=full[full.y==1]
            u=pd.concat([full[full.y==0].iloc[:int(len(pos)*(1-frac)/frac)],pos])
            X=u[['v','ni']].to_numpy()
            p=mixture(X,X)
            replay.append(dict(case=case,mix=frac,**stats(u.y,u.year,p)))
        f=full.loc[matched]
        X=f.loc[a,['v','ni']].to_numpy()
        T=f.loc[b,['v','ni']].to_numpy()
        p=probs.copy()
        p['GMM_prior_years']=mixture(X,T)
        p['GMM_batch']=mixture(T,T)
        p['forest_2']=forest(X,T,y)
        for name,cols in [('Arnett',['v','ni','mass']),('SALT',['c','stretch']),
                          ('dual',['v','ni','mass','c','stretch','ratio','salt','arnett']),
                          ('dual_no_chi',['v','ni','mass','c','stretch'])]:
            p[name]=forest(f.loc[a,cols].values,f.loc[b,cols].values,y)
        p['hybrid']=.5*(p['dual']+p['OANet_binary'])
        for arm,values in p.items():
            test[case+'_'+arm]=values
            scores.append(dict(case=case,arm=arm,**stats(test.y,test.year,values)))
        for original,alt in [('GMM_prior_years','hybrid'),('GMM_batch','hybrid'),
                             ('OANet_binary','hybrid'),('dual','hybrid')]:
            intervals.append(paired(test.y,test.year,p[original],p[alt]).assign(case=case,ref=original,arm=alt))
        pd.DataFrame(scores).to_csv(OUT/'binary.csv',index=False)
        pd.concat(intervals).to_csv(OUT/'binary_intervals.csv',index=False)
        pd.DataFrame(replay).to_csv(OUT/'mixtures.csv',index=False)
        print(case,'complete',flush=True)
    test.to_csv(OUT/'binary_scores.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
