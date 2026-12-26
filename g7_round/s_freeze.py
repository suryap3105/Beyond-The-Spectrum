"""Single primary-seed refit. A start record blocks silent repeat fitting."""
from s_select import *
from s_roster import verify
def main():
    P=setup()
    for f in ['choice.json','s_select.py','s_freeze.py']:d.committed(Path(f))
    p,x=frame()
    rec=d.read(Path('choice.json'))
    arm=rec['selected']
    assert arm==('C2' if rec['delta']>=3 else 'C1')
    h=hfeatures(p) if arm=='C2' else None
    for s in cfg['stability']:read_arm(arm,s)
    ok=p.supported
    assert ok.sum()==6111
    frozen=d.read(verify(d.host/'eligibility/freeze.json'))
    d.pinned(d.tail/'E/fit/P0prime.joblib',frozen['P0prime'])
    r=d.base/'risk_control/run'
    for key,sig in frozen['r1_weights'].items():d.pinned(r/key,sig)
    for key,k in [('protocol','r1_protocol'),('thresholds','r1_thresholds')]:
        d.pinned(r/(key+'.json'),frozen[k])
    cut=d.read(r/'protocol.json')['cuts']
    assert '90' in cut
    dest=Path('freeze')
    dest.mkdir()
    seed=cfg['trial_seed']
    card=dict(selected=arm,seed=seed,training=int(ok.sum()),ibc=int(p.kind[ok].eq(1).sum()),
        supervised_keys=d.hashlib.sha256('\n'.join(p.index[ok]).encode()).hexdigest(),
        registration=REG,config_sha256=d.sha(Path('S_CONFIG.json')),choice=d.sha(Path('choice.json')),
        implementation=d.audit['implementation'],input_receipt=d.sha(Path('inputs/receipt.json')),
        gate={'blind_day90':cut['90'],'reference':frozen,'status':'unchanged'},
        host_receipt=d.sha(Path('host2020/receipt.json')) if arm=='C2' else None,
        versions=[sklearn.__version__,lightgbm.__version__,joblib.__version__],
        features=list(x.columns),hosts=[] if h is None else list(h.columns),
        adapter=d.sha(Path('s_fit.py')),g7_protocol=d.sha(Path('G7_PROTOCOL.md')))
    save(dest/'config.json',card)
    m=fit(arm,x[ok],h[ok] if h is not None else None,p.kind[ok],seed,P)
    joblib.dump(m,dest/'candidate.joblib',compress=3)
    reloaded=joblib.load(dest/'candidate.joblib')
    assert reloaded['cols']==card['features'] and reloaded.get('host_cols',[])==card['hosts']
    seal=dict(config_sha256=d.sha(dest/'config.json'),model_sha256=d.sha(dest/'candidate.joblib'),selected=arm,
              fitted_once=True,reloaded=True,scored_on_lock=False,full_training_scored=False)
    save(dest/'receipt.json',seal)
    print(seal)
if __name__=='__main__':
    with threadpool_limits(1):main()
