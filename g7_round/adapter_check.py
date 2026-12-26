"""Tests on synthetic fixtures and positively projected earlier open, cleared parents only."""
from s_fit import d,pd,np,Path,joblib,setup,cfg
from s_roster import save,verify
import blind_adapter as a
import pyarrow.dataset as ds
from scipy.special import expit

def main():
    setup()
    for k in ['blind_adapter.py','ADAPTER.md','adapter_check.py','S_VERIFICATION.md','freeze/receipt.json']:
        d.committed(Path(k))
    r=d.base/'risk_control/run'
    conf=d.conf
    receipt=d.read(Path('freeze/receipt.json'))
    card=d.read(d.pinned(Path('freeze/config.json'),receipt['config_sha256']))
    assert card['selected']=='C2'
    source=d.read(d.host/'eligibility/freeze.json')
    cuts=d.read(d.pinned(r/'protocol.json',source['r1_protocol']))['cuts']['90']
    assert cuts==card['gate']['blind_day90']
    for k,v in source['r1_weights'].items():d.pinned(r/k,v)
    f=joblib.load(r/'final_90_free.joblib')
    assert f[1]==card['features']
    ref=joblib.load(d.pinned(d.tail/'E/fit/P0prime.joblib',source['P0prime']))
    assert ref['cols']==card['features']
    sp=d.read(conf/'release.json')
    d.pinned(conf/'public.txt',sp['booster'])
    paths=[d.base/'risk_control'/k for k in ['data.py','inference.py','physical.py','fits.py','protocol.py','temporal.py']]
    paths+=[d.base/'ibc_comparison'/k for k in ['physics.py','surfaces.py','response.npz']]
    paths+=[conf/k for k in ['prefixes.py','sp_score.py','release.json','nested.py','public.yaml','public.txt','hosts.py','hosts.sql']]
    paths+=[d.host/k for k in ['.temp/compat/superphot_plus/surveys/ztf.yaml','b_match.py','H0_CONFIG.json','match.py','photo_screen.py']]
    paths+=[Path(k) for k in ['s_fit.py','blind_adapter.py','ADAPTER.md','STAGE1_REFERENCE.json','G7_PROTOCOL.md','G7_PROTOCOL_DRAFT.md','freeze/config.json','freeze/receipt.json']]
    hashes={k.as_posix():d.sha(k) for k in paths}
    inputs=np.array([[12,0,3,1],[22,1,5,1],[23,0,8,1],[21,1,7,1],[111,1,12,1],[111.05,0,8,1]],float)
    v=a.episode(inputs)
    assert list(v[:,0])==[21,22,23,111] and a.episode([]).shape==(0,4)
    assert a.status(v[:3],[0,0],27.5,None,[])[0]=='insufficient'
    assert a.status(v[:0],[0,0],27.5,None,[])[0]=='empty'
    def failed(*args,**kwargs):raise RuntimeError()
    assert a.status(v,[0,0],27.5,failed,[])[0]=='failed'
    assert a.gate([np.nan,0,-3],np.array([.9,.1,.01]),np.array([.9,.1,.01]),cuts).tolist()==[True,True,False]
    assert a.gate_margins([cuts['physical_blind'],np.nan],[-100,cuts['temporal']],cuts).all()
    for n in range(957):
        assert a.stage1_check(956,n,700)['rates_pass']==(786<=n<=956)
        assert a.stage1_check(956,900,n)['rates_pass']==(584<=n<=774)
    tie=pd.Series(list(range(30,2,-1))+[2,2,1,np.nan])
    assert a.budget(tie,tie.notna()).sum()==28
    assert a.budget(tie,tie.notna()&tie.ne(30)).sum()==29
    q=pd.read_parquet(d.grab('prefix/eligible.parquet'),columns=['parent','year','admit'])
    q=q[q.year.isin([2024,2025])].set_index('parent',verify_integrity=True)
    assert len(q)==1670 and q.admit.sum()==1186
    h=pd.read_parquet(verify(conf/'hosts/features.parquet')).set_index('parent').loc[q.index]
    x=a.host_inputs(h,card['hosts'])
    assert x.shape==(1670,7) and x.loc[~h.associated].isna().all().all()
    # Use only the two frozen margins for the earlier identity-cleared reference.
    select=ds.field('parent').isin(q.index.tolist()) & (ds.field('horizon')==90)
    z=ds.dataset(str(r/'locked.parquet'),format='parquet').to_table(
       columns=['parent','physical_blind_raw','temporal_raw'],filter=select,use_threads=False)
    assert z.num_rows==len(q) and set(z['parent'].to_pylist())==set(q.index)
    z=z.to_pandas(ignore_metadata=True).set_index('parent',verify_integrity=True).loc[q.index]
    assert np.array_equal(a.gate_margins(z.physical_blind_raw,z.temporal_raw,cuts),q.admit)
    assert not Path('adapter_receipt.json').exists()
    save(Path('adapter_receipt.json'),dict(implementation=d.audit['implementation'],gate_rows=len(q),discrepancies=0,
        observed_cutoffs=cuts,prior_hashes=source,dependency_hashes=hashes,synthetic_threshold_checks=1914,
        schema_verified_on_sealed=False,locked_science_used=False,selected_full_fit_scored=False))
    print('Verified opened admission decisions',len(q),'quality check inputs',1914)
if __name__=='__main__':main()
