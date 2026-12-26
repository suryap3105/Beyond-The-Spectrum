"""Independent invariants, baseline reproduction, archive replay without joining labels, and release check."""
from features_p import *
from train_p import F,M,infer
from fit_p import upper,curve,bank,fit,summary_grid,summarize
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar
def math_checks():
    grid=bank()
    for x in [-60.,-20.,-10.01,-5.,0.,5.]:
        assert abs(upper(x)[0]+log_ndtr(x))<2.e-5
    for p in grid[::37]:
        for b in (0,1):
            assert curve(p,-p[0]-.01,b)==0
            assert all(curve(p,t,b)>=0 for t in np.arange(-60,91,1.))
    d=np.array([[0.,0.,100.,10.],[3.,0.,140.,12.],[9.,0.,180.,15.],[35.,0.,50.,13.]])
    l=np.array([[-2.,0.,65.],[-7.,0.,35.]])
    z,_=fit(d,l,grid[:60],0.,-1)
    for k in range(0,60,5):
        g=np.array([curve(grid[k],t,0) for t in d[:,0]])
        r=np.array([5*curve(grid[k],t,0)/f for t,b,f in l])
        def loss(a):
            return .5*(((d[:,2]-a*g)**2/(d[:,3]**2+(.09*180)**2)).sum()+(a/720)**2)-log_ndtr(5-r*a).sum()
        a=minimize_scalar(loss,method='bounded',bounds=(0.,5000.)).x
        assert loss(z[1,k,1])-loss(a)<.001
    assert (z[1,:,1]<=z[0,:,1]+1e-7).all()
    result=summarize(d,l,0.,grid,summary_grid(grid))
    assert np.isnan(result[1][0][8]) and np.isnan(result[1][0][12])
def audit():
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    C.verify(A/'joint_seal.json')
    math_checks()
    h,z=cohort();y=h.truth.map(B.codes).to_numpy(int);q=h.quality.values
    assert (N,(~q).sum(),sum(y==2),sum((y==2)&~q))==(4577,1493,213,83)
    v=df(R/'availability.csv')
    assert v.index.equals(h.index.append(z.index)) and not v.live.any() and v.receipt.isna().all()
    assert sum(v.spec.values[:N]&(y==2)&~q)==2
    lim=pd.read_csv(R/'pretrigger.csv.gz')
    assert lim.dt.between(-60,-2/86400).all() and not lim.duplicated(['oid','night','fid']).any()
    assert len(lim)==89871 and np.array_equal(v.index.values[lim.i],lim.oid)
    assert np.allclose(lim.mjd-v.trigger.values[lim.i],lim.dt,atol=1e-7)
    a=pd.read_csv(R/'interval_check.csv')
    assert len(a)==4486 and np.sum(~q[a.i])==1402 and a.i.is_unique
    assert (a.night>np.floor(v.trigger.values[a.i])).all()
    p=np.load(R/'base.npz')
    curves=joblib.load(R/'curves.joblib');limits=joblib.load(R/'limits.joblib')
    assert len(curves)==len(limits)==len(v)
    for i,d in enumerate(curves):
        if len(d):assert d[:,0].min()>=p['trig'][i]-1e-7 and d[:,0].max()<=p['trig'][i]+90+1e-7
        assert B.usable(d)==p['ok'][i]
    for mode in ['main','stress','day30']:
        a=np.load(R/(mode+'.npz'))
        ok=a['ok']
        assert np.array_equal(p['ids'],a['ids']) and not (ok&~p['ok']).any()
        assert np.isfinite(a['fit'][1,ok,0]).all()
        assert np.allclose(a['fit'][0,a['counts'][:,:2].sum(1)==0],a['fit'][1,a['counts'][:,:2].sum(1)==0],equal_nan=True)
    seen=[]
    for rep in range(32):
        with np.load(F/f'rot{rep:02}.npz') as b:
            splitcheck([b[k] for k in ['tr','ca','th','ix']])
            assert max(b['ca'])<MAIN and max(b['th'])<MAIN
            if rep<30:
                with np.load(A/'extension'/f'rot{rep:02}.npz') as prev:
                    for key in ['tr','ca','th','ix']:assert np.array_equal(prev[key],b[key])
                    assert np.allclose(b['gr'],prev['expanded'],rtol=0,atol=1e-9)
            if rep<5:seen.extend(b['ix'])
    assert sorted(seen)==list(range(N))
    for family,file in [('development','development'),('color','color_predictions')]:
        m=pd.read_csv(R/(family+'_metrics.csv')).set_index(['group','key'])
        with np.load(R/(file+'.npz')) as b:
            assert np.array_equal(b['ids'],h.index)
            for k in set(m.index.get_level_values('key')):
                f=b[k];ok=f[:,3]>=0
                assert np.allclose(f[ok,:3].sum(1),1) and np.isnan(f[~ok,:3]).all()
                for grp,u in [('combined',np.ones(N,bool)),('sparse',~q),('well',q)]:
                    for field,val in metric(y[u],f[u]).items():
                        assert np.isclose(m.loc[(grp,k),field],val,equal_nan=True),(k,grp,field)
        assert not m.loc['sparse'].passes.any()
    for name in ['effects','color_effects']:
        tab=pd.read_csv(R/(name+'.csv'))
        assert tab.factors.nunique()==15 and len(tab)==105
    for name in ['refits','color_refits']:
        assert pd.read_csv(R/(name+'.csv')).rep.nunique()==25
    x,ok=features()
    opts=json.loads((M/'calibration.json').read_text())
    assert len(opts)==37 and set(opts)==set(x)
    with np.load(M/'unlabelled.npz') as b:
        assert np.array_equal(b['ids'],z.index)
        for name,u in opts.items():
            model=joblib.load(M/(name+'.joblib'))
            pred=score(infer(name,model,x[name][N:]),np.array(u),ok[N:])
            assert np.allclose(pred,b[name],atol=1.e-9,rtol=0,equal_nan=True),name
    assert not pd.read_csv(R/'selection.csv').advance.any()
    assert not pd.read_csv(R/'archive_metrics.csv').query("group=='enrolled'").passes.any()
    with np.load(R/'visit_predictions.npz') as a,np.load(R/'development.npz') as b:
        i=h.index.get_indexer(a['ids'])
        assert len(i)==603 and min(i)>=0 and sum(y[i]==2)==28
        assert np.allclose(a['both_kept'],b['observer'][i],rtol=0,atol=1.e-9)
        tab=pd.read_csv(R/'visit_metrics.csv').query("group=='enrolled'").set_index('key')
        for k in tab.index:
            for label,val in metric(y[i],a[k]).items():assert np.isclose(tab.at[k,label],val,equal_nan=True)
    for kind in ['fields','sectors']:
        with np.load(R/(kind+'.npz')) as t:
            assert len(np.unique(t['block']))==5 and np.isfinite(t['full']).all()
    print('Verified profile optimizer, history windows, identities, folds, prior predictions, 37 archive models, development scorecards, both factorials, 50 refit rotations and closed selection.')
if __name__=='__main__':audit()
