"""The only predictor inputs are g/r features, within-window measurements, foreground extinction and geometric host hypotheses."""
from common_p import *
from physical import distances
from fit_p import FIELDS
FACTORS=['timing_decline','color_shoulder','uncertainty','spectroscopic_host']
TAGS=['gr','timing','color','shape','spread','timing_spread','color_spread','observer',
      'host','timing_host','color_host','shape_host','spread_host','timing_spread_host','color_spread_host','full']
EXTRA=['no_limits','no_limits_host','soft_limits','guarded','availability','observer_mask','counts','early_limits','photo',
       'age_only','decline_only','gr_balanced','balanced','pair_gr','pair','pair_observer','pair_no_limits','direct','gr_direct','gr_source1','source1']
REFIT=['gr','observer','full','no_limits','balanced','pair']
CHECK=['gr','observer','no_limits','full','pair','direct','availability']
TRANSFER=['gr_source1','source1']
def features(mode='main'):
    a=dict(np.load(R/(mode+'.npz')))
    orig=dict(np.load(R/'base.npz'))
    assert np.array_equal(a['ids'],orig['ids']) and list(a['names'])==FIELDS
    host=df(R/'hosts.csv')
    assert np.array_equal(a['ids'],host.index) and not host.live_eligible.any()
    possible=host.accepted.values&(host.release_bound.values<orig['trig'])&a['ok']
    def distance(name):
        z=np.where(possible,host[name].values,np.nan)
        e=np.where(possible,host[{'spec_z':'spec_e','z':'ze'}[name]].values,np.nan)
        if mode=='stress':
            rng=np.random.default_rng(102605)
            z=np.maximum(.001,z+rng.normal(size=len(z))*e)
            z[rng.random(len(z))>host.assoc_weight.values]=np.nan
        dm,der,_=distances(z)
        return z,dm,der*e
    spec=distance('spec_z');photo=distance('z')
    def groups(f,dist):
        s=pd.DataFrame(f,columns=FIELDS)
        get=lambda k:s[k.split()].to_numpy()
        timing=get('age rise phase dm15r dm30r dm15g')
        color=get('lag shoulder color dcolor15 dcolor30')
        unc=get('u_age u_rise u_phase u_dm15r u_dm30r u_dm15g u_lag u_shoulder u_color u_dcolor15 u_dcolor30 u_mg u_mr ess discrepancy')
        # Absolute magnitude proxies at model primary peaks, rest-frame timing, no raw galaxy redshift or provenance.
        z,dm,de=dist
        host=np.column_stack([s.mg-dm,s.mr-dm,np.hypot(s.u_mg,de),np.hypot(s.u_mr,de),
                  s.rise/(1+z),s.age/(1+z),s.lag/(1+z)])
        return [timing,color,unc,host]
    b,c=a['fit'];g=groups(c,spec);u=groups(b,spec)
    gr=a['gr']
    def stack(parts):
        return np.column_stack([gr,*parts]).astype('f4',copy=False)
    x={tag:stack([q for i,q in enumerate(g) if j&(1<<i)]) for j,tag in enumerate(TAGS)}
    x['no_limits']=stack(u[:3]);x['no_limits_host']=stack(u)
    mix=.75*b+.25*c
    mix[:,13:26]=np.sqrt(.75*b[:,13:26]**2+.25*c[:,13:26]**2+.1875*(b[:,:13]-c[:,:13])**2)
    x['soft_limits']=stack(groups(mix,spec))
    safe=c.copy()
    safe[(c[:,26]<5)|(c[:,27]>5)]=np.nan
    safe[:,:13][safe[:,13:26]>np.array([7,7,7,.3,.45,.3,3,.15,.30,.3,.45,.45,.45])]=np.nan
    x['guarded']=stack(groups(safe,spec))
    x['photo']=stack(groups(c,photo))
    x['availability']=stack([np.isfinite(np.column_stack(g)),a['counts'][:,:2]>0])
    x['observer_mask']=stack([*g[:3],np.isfinite(g[3])])
    x['counts']=stack([np.log1p(a['counts'][:,:2])])
    x['early_limits']=stack([a['counts']])
    x['age_only']=stack([g[0][:,:3]])
    x['decline_only']=stack([g[0][:,3:]])
    for name in ['gr_balanced','gr_source1','pair_gr','gr_direct']:x[name]=gr
    for name in ['balanced','pair','direct','source1']:x[name]=x['full']
    x['pair_observer']=x['observer'];x['pair_no_limits']=x['no_limits']
    assert set(x)==set(TAGS+EXTRA)
    assert all(not np.isinf(m).any() for m in x.values())
    assert not np.isfinite(g[3][~np.isfinite(spec[0])]).any()
    return x,a['ok']
