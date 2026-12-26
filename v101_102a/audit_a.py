"""Offline checks on retained parents, raw acquisition snapshots, roles, replay and paired scores."""
from assess_a import *
from cadence_a import design,COST,BUDGET
from sklearn.metrics import average_precision_score
def close(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1e-9,equal_nan=True)
def verify_inputs():
    for key in ['data','transfer','fit','forecast','visits','cadence']:check(key)
    snapshots=0
    for path in S.glob('*.json'):
        z=json.loads(path.read_text());f=path.with_name(path.stem+'.csv.gz')
        assert sha(f)==z['sha256'] and z['endpoint']==tap
        with gzip.open(f,'rt') as v:assert sum(1 for _ in v)-1==z['n']
        assert '60675' in z['query'] or path.stem=='fields'
        snapshots+=1
    W.init();a=W.a;h=W.h
    enabled=a[a.training_allowed]
    assert len(enabled)==48 and enabled.parent.is_unique and not set(enabled.parent)&set(h.parent)
    idt=df(B.V/'inputs/identity_records.csv.gz')
    assert not B.veto(enabled,idt).any()
    assert not enabled.alias_overlap.notna().any() and not enabled.veto.any() and not enabled.known.any()
    assert not enabled.hold.any() and not enabled.taxonomy_hold.any() and not enabled.conflict.any()
    assert enabled.sep.le(3).all() and enabled.second_sep.gt(3).all() and enabled.lag_spec.between(0,180).all()
    assert enabled.trigger.add(90).le(END).all() and enabled.observed.le(enabled.created).all()
    assert enabled.spec_id.notna().all() and enabled.classification_receipt_mjd.isna().all()
    train=enabled[~enabled.quality];data=U.read(R/'sparse_training.npz')
    assert train.index.tolist()==data['ids'].tolist()==df(R/'sparse_training.csv').index.tolist()
    assert train.truth.value_counts().to_dict()=={'Ia':27,'II':8,'Ibc':5} and data['truth'].tolist()==train.truth.tolist()
    assert not df(R/'independent.csv').V11_eligible.any()
    old=joblib.load(R/'original.joblib');new=joblib.load(R/'new.joblib')
    original=joblib.load(U.U/'curves.joblib')[:N];assert len(old)==1493
    for i,k in enumerate(train.index):
        for name in ['base','full','limits']:
            start,end=data[name+'_offsets'][i:i+2]
            close(data[name][start:end],new['visits'][k][name] if name!='limits' else new['limits'][k])
        assert not K.V.qd(new['visits'][k]['base']) and B.usable(new['visits'][k]['base'])
    u=U.read(R/'fresh.npz')
    assert np.array_equal(u['ids'],a.index)
    for k in range(5):
        for name,level in [('base',0),('full',2)]:
            for branch,v in frozen(k,W.data['x'][level,N:],W.data['z'][level,N:]).items():
                close(u[branch+'_'+name][k],v)
    change=df(R/'original_visits.csv')
    assert change.new_det.sum()==1744 and change.new_forced.sum()==138
    assert (change.new_det+change.new_forced>0).sum()==491
    idx=np.flatnonzero(~h.quality.values);ledger=df(R/'visit_design.csv');vis=U.read(R/'visit_inputs.npz');calls=U.read(R/'visit_calls.npz')
    assert np.array_equal(h.index[idx],vis['ids']) and np.array_equal(vis['ids'],calls['ids'])
    for b,i in enumerate(idx):
        oid=h.index[i];o=old[oid];d=o['full']
        assert np.array_equal(o['base'],original[i])
        assert len(d)-len(o['base'])==change.at[oid,'new_det']+change.at[oid,'new_forced']
        assert np.all(np.diff(d[:,0])>=0) and d[0,0]>=h.trigger.iloc[i]-1e-6 and d[-1,0]<=h.trigger.iloc[i]+90+1e-6
        assert len(unique(o['base'],d))==len(d)-len(o['base'])
        choices,meta=design(d)
        for name in COST+BUDGET:
            s0=ledger.at[oid,'indices_'+name]
            v=np.fromstring(s0,sep=' ',dtype=int) if pd.notna(s0) else np.array([],int)
            assert np.array_equal(v,choices.get(name,[]))
            assert vis['ok_'+name][b]==(len(v)>0 and B.usable(d[v]))
        if meta['first']:
            assert len(choices['same'])==len(choices['color']) and meta['gap']<=7
            assert len(pairs(d[choices['same']],h.MWEBV.iloc[i]))==0 and len(pairs(d[choices['color']],h.MWEBV.iloc[i]))==1
        if meta['second']:
            c=pairs(d[choices['repeat2']],h.MWEBV.iloc[i])
            assert len(c)==2 and np.ptp(c[:,0])>=5-1.e-6 and meta['gap2']<=7
    for name in COST+BUDGET:
        for policy in POL:
            v=calls[policy+'__'+name]
            assert np.array_equal(v[:,3]>=0,vis['ok_'+name]) and np.isnan(v[~vis['ok_'+name],:3]).all()
    print('Verified',snapshots,'snapshots, both identifier screens, new spectra-linked rows, visit budgets and matched controls',flush=True)
def check_release():
    import roster_a
    roster_a.verify()
    from cross_a import crossed
    pd.testing.assert_frame_equal(crossed(),pd.read_csv(R/'crossed.csv'),check_dtype=False,atol=1e-9,rtol=0)
    saved=U.read(R/'followup.npz')
    assert np.array_equal(saved.pop('ids'),K.ids[:N])
    cuts=pd.read_csv(R/'followup_cuts.csv',float_precision='round_trip').set_index(['key','fold'])
    assert len(cuts)==len(saved)*5 and cuts.index.is_unique
    summary=pd.read_csv(R/'followup.csv').set_index(['group','key'])
    main=U.read(R/'heldout.npz')
    for key,v in saved.items():
        if key in main:close(v,main[key])
        closed=np.zeros(N,bool)
        for k in range(5):
            test=K.roles(k)['test']
            cut=cuts.loc[(key,k),'cutoff']
            closed[test]=cut>1
            assert np.array_equal(v[test,2]>=cut,v[test,3]==2)
        for group in ['sparse','combined']:
            j=K.group_masks()[group];y=K.y[j];q=v[j];m=summary.loc[(group,key)]
            for col,val in U.metric(y,q).items():close(float(val),float(m[col]))
            old=main[key.split('__')[0]+'__baseline'][j,3]==2
            lost=old&(y==2)&(q[:,3]!=2)
            assert sum(lost&closed[j])==m.old_true_lost_closed and sum(lost&~closed[j])==m.old_true_lost_open
            assert m.TP==sum(old&(y==2))-sum(lost)+m.gained
            assert m.top_closed+m.top_called+m.top_not_called_open==m.tp_at_2
    eligibility=df(R/'eligibility.csv')
    allowed=eligibility[eligibility.eligibility!='exclude_prior_index']
    assert allowed.index.equals(df(R/'independent.csv').index)
    assert allowed.index.equals(W.a[W.a.training_allowed].index)
    assert not eligibility.V11_eligible.any()
    usable=allowed[allowed.eligibility=='sparse_training']
    b=U.read(R/'sparse_training.npz')
    idx=pd.Index(W.ids).get_indexer(usable.index)
    assert (idx>=N).all() and np.array_equal(usable.parent,b['parents'])
    for out,src,level in [('original','x',0),('recovered','x',2),('peak_original','z',0),('peak_recovered','z',2)]:
        close(b[out],W.data[src][level,idx])
    tr=U.read(R/'fresh.npz')
    results=pd.read_csv(R/'independent_transfer.csv',dtype={'rep':str})
    assert len(results)==48 and not results.duplicated(['key','group','rep']).any()
    for row in results.itertuples():
        a=tr[row.key];sel=W.a.training_allowed.to_numpy().copy()
        if row.group=='sparse':sel&=~W.a.quality.to_numpy()
        v=a[tr['fold'],np.arange(len(sel))] if row.rep=='assigned' else a[int(row.rep)]
        for col,val in U.metric(W.y[N:][sel],v[sel]).items():close(float(val),float(getattr(row,col)))
    print('Verified the training export, transfer results, cutoff diagnostics and crossed controls',flush=True)
def audit():
    if not __debug__:raise RuntimeError('Use assertions')
    verify_inputs()
    counter=0
    for k in range(42):
        b=U.read(F/f'v{k:02}.npz');s=K.roles(k);ix=s['test'];order=np.r_[s['cal'],s['cut'],ix]
        for key,v in [('ix',ix),('cal',s['cal']),('cut',s['cut'])]:assert np.array_equal(v,b[key])
        assert b['stamp'].item()==B.sha(R/'fit_seal.json')
        with np.load(U.F/f'fold{k:02}.npz') as b0:ref=dict(zip(b0['keys'],b0['values']))
        scenarios={**ARMS,**(EXTRA if k<5 else {})}
        for arm,(lev,kind) in scenarios.items():
            tr=b['tr_'+arm];inc=W.supplement(k,kind)
            assert np.array_equal(tr,np.r_[s['train'],inc]) and set(tr).isdisjoint(order)
            assert not set(W.ids[tr])&set(W.ids[order])
            if kind=='sparse':assert (W.a.iloc[inc-N].training_allowed&~W.a.iloc[inc-N].quality).all()
            if k<5 and arm in ['training','information','both']:
                model=joblib.load(F/f'model{k:02}_{arm}.joblib')
                raw=G.heads(model,W.data['x'][lev,order],W.data['z'][lev,order],False)
                for name,v in raw.items():close(v,b['raw'][b['keys'].tolist().index(name+'__'+arm)])
        for name,raw,v,param in zip(b['keys'],b['raw'],b['values'],b['params']):
            branch,arm=name.split('__')
            if arm=='baseline':close(v,ref[branch])
            if arm.startswith('fixed'):close(param,b['params'][b['keys'].tolist().index(branch+'__baseline')])
            else:
                exp,c,r=W.score(raw,s);close(param,np.r_[c,r['cut']]);close(v,exp)
            close(v,Y.decide(U.T.predict(Y.raw3(raw[-len(ix):]),0,2,param[:2]),param[2]))
            close(v[:,:3].sum(1),1.);counter+=1
    p=join(0);saved=U.read(R/'heldout.npz');assert np.array_equal(saved.pop('ids'),W.ids[:N])
    metrics=pd.read_csv(R/'metrics.csv').set_index(['group','key'])
    gates=pd.read_csv(R/'gates.csv').set_index(['group','key','metric'])
    assert len(gates)==len(p)*16 and gates.index.is_unique
    for name,v in p.items():
        close(v,saved[name])
        for group in ['combined','sparse']:
            j=K.group_masks()[group];y=K.y[j];m=detail(y,v[j])
            close(m['AP'],average_precision_score(y==2,v[j,2]))
            for key,value in m.items():close(float(value),float(metrics.loc[(group,name),key]))
            for key,ok in U.evaluate(m).items():assert ok==gates.loc[(group,name,key),'passed']
    tests=pd.read_csv(R/'selection.csv')
    assert np.array_equal(tests.advance,tests[['support','absolute','gains','noninferior','sources','transfer']].all(axis=1))
    assert pd.read_csv(R/'refits.csv').query("group=='sparse'").groupby('key').size().eq(25).all()
    check_release()
    print('Verified 42 original partitions,',counter,'prediction sets,',len(gates),'gate values and 25 matched refits')
if __name__=='__main__':audit()
