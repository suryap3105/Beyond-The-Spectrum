from s_select import *
import s_host
def checks():
    for name in ['s_check.py','S_PREFIT_CHECK.md','s_select.py','s_metrics.py','s_freeze.py']:d.committed(Path(name))
    setup();s_host.setup()
    q,_=frame()
    z,f=read_arm('C1',cfg['trial_seed'])
    v=q.loc[q.year.ge(2021)]
    assert v.index.equals(z.index) and v[z.columns[:-1]].equals(z.iloc[:,:-1])
    assert z.score.notna().equals(v.admit&v.supported)
    caps=capacities(q)
    assert sum(caps.values())==round(62*len(v)/2029)
    for r in f.itertuples():
        assert str(r.last_train) and pd.Timestamp(r.last_train)+pd.Timedelta(days=90)<pd.Timestamp(r.origin)
        assert caps[r.year]==r.capacity and r.train==r.witnessed+r.label_timing_unknown
    assert pick(pd.Series([3,2,2,1,np.nan]),2).tolist()==[True,False,False,False,False]
    assert pick(pd.Series([3,2,2,1,np.nan]),3).tolist()==[True,True,True,False,False]
    w=q[q.year.eq(2020)].reset_index().sort_values('manifest_row',ignore_index=True)
    a=pd.read_csv('preflight/centres.csv',float_precision='round_trip')
    assert len(w)==len(a)==604 and list(a)==['idx','ra','dec'] and w[['ra','dec']].equals(a[['ra','dec']])
    sql=Path('S_STRM.sql').read_text().replace('S_centres_2ca7122','HC_centres_68a4d7f').replace('S_cones_2ca7122','HC_cones_68a4d7f')
    assert sql.strip()==(d.conf/'hosts.sql').read_text().strip()
    st=d.read(Path('STAGE1_REFERENCE.json'))
    d.pinned(Path('STAGE1_REFERENCE.csv'),st['sha256'])
    ref=v[v.year.between(2024,2025)]
    assert len(ref)==st['n'] and ref.supported.sum()==st['fit'] and ref.admit.sum()==st['admit']
    limits={}
    for key in ['fit','admit']:
        a=[t for t in range(957) if abs(1670*t-956*st[key])*10<=956*1670]
        limits[key]=[min(a),max(a)]
    report=dict(eligible=len(q),n_rolling=len(v),n_scorable=int(z.score.notna().sum()),n_2020=len(w),budget=caps,
        stage1_pass_counts_for_956=limits,queue_tie_examples=True,rank_performance_inspected=False,
        completed_folds=len(f),implementation=d.audit['implementation'])
    save(Path('s_guard_checks.json'),report)
    print(report)
if __name__=='__main__':checks()
