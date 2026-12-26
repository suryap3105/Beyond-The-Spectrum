"""Independent gate, rank, timestamp, missing-passband and sampling tests."""
from verify_sample import *
from scipy.stats import binom
def run():
    assert minimum()==398 and rank(397) is None and rank(398)==398
    assert calibrate([])['threshold'] is None and calibrate(np.arange(397))['threshold'] is None
    for n in [398,474,650,1500,3000]:
        k=rank(n)
        assert np.isclose(bound(n,k),binom.cdf(n-k,n,.0075),atol=1e-11)
        assert bound(n,k)<=.05<bound(n,k-1)
    t=calibrate(np.ones(500))['threshold']
    assert list(decisions(np.array([t,t+1]),np.ones(2,bool),False,t))==['uncertain','automatic']
    try:calibrate([np.nan])
    except ValueError:pass
    else:raise AssertionError('invalid scores')
    u=pd.DataFrame(dict(phase=range(20),zone='below',sparse=False,fit_status='fit',stratum='a'))
    u.loc[10:,'stratum']='b'
    v=allocate(u,SPEC['verification'])
    assert v.equals(allocate(u,SPEC['verification']))
    z=v[v.draw].copy()
    y=z.stratum=='b'
    z['decision']=np.where(y,'automatic','uncertain')
    e=ipw(z,y)
    assert e['TP']==10 and e['TN']==10 and e['FP']==0
    try:ipw(z,y.iloc[1:])
    except ValueError:pass
    else:raise AssertionError('missing data')
    x=pd.DataFrame(dict(temporal=[1.,-2.],baseline=[.1,.1],physical=[np.nan,np.nan],physical_blind=[np.nan,np.nan]))
    out=apply(x,dict(physical=0,physical_blind=0,temporal=0,baseline=0),.5)
    assert out.combined_admit.tolist()==[True,False] and out.combined.iloc[0]==1.
    print('NP rank, ties, insufficiency, randomized sampling, IPW and fit failure checks pass',flush=True)
    from temporal import TimeModAttn,torch,inputs,collate,raw
    m,c=data()
    v=np.array([[100.,0,20.,2.],[103.,0,30.,2.],[110.,1,200.,.1]])
    a=prefix(v,7)
    assert np.array_equal(a,v[:2])
    for name in ['baseline','sparse']:
        state=torch.load(W/f'inner_{name}.pt',weights_only=True)
        model=TimeModAttn(state['variant'])
        model.load_state_dict(state['model'])
        model.eval()
        def inp(x):return inputs(raw(x,m.iloc[0]),False,state['mu'],state['sd'])
        with torch.no_grad():
            first=inp(a)
            one=model(collate([first]))
            duo=collate([first,inp(v),inp(v[2:])])
            two=model(duo)
            assert torch.isfinite(two).all() and torch.allclose(one,two[:1],atol=2e-5)
            for x,mask in duo:x[~mask]=999
            assert torch.allclose(two,model(duo),atol=2e-5)
    print('one-band, single detection, prefix and padding checks pass',flush=True)
    from fits import fit_one
    count=0
    for h in DAYS:
        f=pd.read_parquet(W/f'physical_{h}.parquet')
        for source in ['core','ZTF 2024 brokers','V10 detections','ATLAS']:
            idx=m.index[(m.source==source)&f.known_status.eq('fit')]
            for k in idx[:2]:
                r=m.loc[k]
                z=fit_one(prefix(c[k],h),r.survey,[r.ext0,r.ext1],r.catalog,r.zp)
                for s in ['salt_loss','arn_loss','cool_loss','plateau_loss']:
                    assert np.isclose(f.at[k,'known_'+s],z[s],atol=1e-6,rtol=1e-6),(k,h,s)
                count+=1
    print('raw physical prefix replays',count,flush=True)
if __name__=='__main__':run()

