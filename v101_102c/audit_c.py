"""Offline receipts, identity, model and sequential policy checks."""
from schedule_c import *
import refit_c as T
from sklearn.metrics import average_precision_score
def close(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=True)
def sources():
    files=sorted(S.rglob('*.json'))
    assert len(files)==113
    ids=set();exps=0;alerts=0
    for f in files:
        m=json.loads(f.read_text())
        path=f.with_suffix('.csv.gz' if 'query' in m else '.gz')
        assert sha(path)==m['sha256']
        raw=gzip.decompress(path.read_bytes())
        if 'query' in m:
            assert '60675' in m['query'] and len(raw.splitlines())==m['n']+1
        elif m['mode']=='alerts':
            oids=m['params']['objectId'].split(',')
            assert not ids.intersection(oids)
            ids.update(oids);a=json.loads(raw);alerts+=len(a)
            assert m['retained']==len(a)<=m['returned']
            assert all(v['i:objectId'] in oids and float(v['i:jd'])-2400000.5<END and int(v['i:fid']) in [1,2] for v in a)
        else:
            assert hashlib.sha256(raw).hexdigest()==m['source_sha256']
            if m['mode']=='ibe':exps+=int(re.search(rb'RowsRetrieved\s*=\s*(\d+)',raw).group(1))
            if m['mode']=='list':assert len(json.loads(raw))==m['returned']<m['params']['nmax']
    assert exps==945408 and alerts==61573
    assert ids==set(df(R/'streams.csv').index)
    print('Verified',len(files),'receipts,',exps,'IRSA rows and',alerts,'pre-cutoff alert rows',flush=True)
def roster():
    h,u=cohort();e=df(R/'reconciled.csv');x=df(R/'recovery.csv');q=df(R/'corrected.csv')
    assert e.index.equals(u.index) and u.parent.is_unique and set(q.index)==set(df(OLD/'sparse.csv').index)-set(df(R/'holds.csv').index)
    assert q.parent.is_unique and len(q)==239 and sum(q.delayed)==66 and len(x)==151
    assert x.exact_id.all() and x.separation.le(3).all() and not x.has_subtype.any()
    assert x.training_allowed.eq(False).all() and np.allclose(x.probability,240/5152)
    assert not set(x.index)&set(q.index) and q.role.eq('test').sum()==50
    c=pd.read_csv(R/'crosscheck.csv');assert len(c)==3*392 and not c.conflict.any() and c.types[c.unknown].isna().all()
    n=df(R/'independent.csv');assert len(n)==22 and sum(n.status.eq('control_sparse'))==1
    assert (n.trigger[n.status=='censored']+90>END).all() and not n.training_allowed.any()
    assert not B.veto(n,pd.read_csv(OLD/'screen_exclusions.csv.gz')).any()
    veto=pd.read_csv(R/'exclusions.csv.gz')
    assert B.veto(n,veto).all() and B.veto(x,veto).all()
    for v in [q,x,n,e,veto]:assert not v.V11_eligible.any()
    for fn,size in [('primary_training',67),('corroborated_training',60)]:
        a=df(R/(fn+'.csv'));w=U.read(R/(fn+'.npz'))
        assert a.role.eq('train').all() and not a.delayed.any() and len(a)==size
        assert np.array_equal(w['ids'],a.index) and np.array_equal(w['truth'],a.truth)
        assert np.array_equal(w['parents'],a.parent) and not set(w['ids'])&set(h.index)
        for k in ['base','full','limits']:
            offsets=w[k+'_offsets'];assert offsets[0]==0 and offsets[-1]==len(w[k]) and np.all(np.diff(offsets)>=0)
    print('Verified exclusions, fixed roles, historical sample and training arrays',flush=True)
def models():
    T.M.init();y=K.y;g=K.group_masks()
    held=U.read(R/'heldout.npz');assert np.array_equal(held['ids'],K.ids[:T.N])
    bad=T.N+T.M.h.index.get_indexer(df(R/'holds.csv').index)
    seen=[];n=0
    for k in range(42):
        a=U.read(T.D/f'f{k:02}.npz')
        orig=T.M.role(k,T.M.SPEC['complete'])
        for arm in ['corrected']+(['training','cutoff','joint'] if k<5 else []):
            s={r:a[arm+'_'+r] for r in orig}
            for r,j in s.items():
                skip=(r=='train' and arm!='cutoff') or (r=='cut' and arm!='training')
                assert np.array_equal(j,orig[r][~np.isin(orig[r],bad)] if skip else orig[r])
            K.splitcheck([s[r] for r in ('train','cal','cut','test')])
            ix=s['test'];ix=ix[ix<T.N]
            if k<5 and arm=='corrected':seen.extend(ix)
            for pol in POLS:
                key=pol+'__'+arm
                p,c,r=T.W.score(a[key+'_raw'],s)
                close(p,a[key]);close(a[key+'_params'],np.r_[c,r['cut']]);n+=1
                if k<5:close(p[:len(ix)],held[key][ix])
    assert sorted(seen)==list(range(T.N))
    for source,table in [(held,'metrics'),(U.read(R/'sensitivity.npz'),'sensitivity')]:
        saved=pd.read_csv(R/(table+'.csv')).set_index(['group','key'])
        for group in ['sparse','combined']:
            j=g[group]
            for key,v in source.items():
                if key=='ids':continue
                d=U.metric(y[j],v[j]);close(d['AP'],average_precision_score(y[j]==2,v[j,2]))
                for m,val in d.items():close(float(val),float(saved.loc[(group,key),m]))
    b=pd.read_csv(R/'selection.csv')
    assert b.advance.equals(b[['full_support','absolute','gains','noninferior','source','transfer']].all(axis=1))
    print('Verified',n,'calibration and cutoff replays across 42 splits plus sensitivity results',flush=True)
def schedules():
    h,u=cohort();q=df(R/'streams.csv');s=df(R/'schedules.csv')
    e=pd.read_csv(R/'timed_events.csv',float_precision='round_trip')
    w=U.read(R/'replay_inputs.npz');a=U.read(R/'calls.npz')
    assert not e.duplicate.any() and e.mjd.lt(END).all() and (e.cost.isna()==e.evidence.isin(['missing','conflict'])).all()
    assert e.offset_s.dropna().abs().le(2).all()
    assert not e.duplicated(['object_id','index']).any()
    assert len(q)==1885 and len(s)==len(q)*len(MODES) and h.index.equals(q.index[:len(h)])
    assert np.array_equal(w['ids'],q.index) and np.array_equal(a['modes'],MODES)
    by=df(R/'schedules.csv').reset_index().set_index(['object_id','mode'])
    streams=joblib.load(R/'streams.joblib')
    slices={k:v for k,v in e.groupby('object_id')}
    for j,(oid,o) in enumerate(q.iterrows()):
        v,lim=streams[oid];f=slices[oid];sec=f.cost.to_numpy()
        assert hashlib.sha256(v.tobytes()).hexdigest()==o.fingerprint
        assert abs(v[0,0]-o.trigger)<1e-6 and v[-1,0]<=o.trigger+90+1e-6 and not v[0,4]
        close(f.mjd.to_numpy(),v[:,0]);close(f.flux.to_numpy(),v[:,2]);close(f.band.to_numpy(),v[:,1])
        assert np.all(np.diff(v[:,0])>=0)
        for b in [0,1]:assert np.all(np.diff(v[v[:,1]==b,0])>2/86400)
        for i,m in enumerate(MODES):
            z=by.loc[(oid,m)];ix=np.fromstring(z.selected,dtype=int,sep=' ')
            assert ix[0]==0 and np.all(np.diff(ix)>0) and (len(ix)<=7 or m=='full') and z.spent==len(ix)-1
            if z.known:close(sum(sec[ix[1:]]),z.seconds)
            if m.endswith('180') and z.scorable:assert z.seconds<=180
            if m.endswith('30'):assert v[ix[-1],0]-o.trigger<=30+1e-6
            if m in ('ordinary','reserve','adaptive','guard','adaptive180','guard180') or j%73==0:
                r,d=replay(v,sec,m,o.MWEBV)
                assert r['selected']==z.selected and r['repeat']==z['repeat'] and r['usable']==z.usable
                if j%73==0 and z.usable and w['fold'][j]>=0:
                    x,g=G.vec(d,lim,o.MWEBV);close(x,w['x'][i,j]);close(g,w['z'][i,j])
        if j%13==0:
            # Changing unobserved future flux or hiding every forced flux cannot change previous choices.
            masked=v.copy();masked[v[:,4]==1,2]=np.nan
            n=max(1,len(v)//2)
            for m in ['reserve','adaptive','guard']:
                take=choose(v,sec,m)[0]
                assert np.array_equal(choose(masked,sec,m)[0],take)
                assert np.array_equal(choose(v[:n],sec[:n],m)[0],take[take<n])
    usable=s.usable.to_numpy().reshape(len(q),-1).T&(w['fold'][None,:]>=0)
    for k in range(5):
        j=usable&(w['fold'][None,:]==k)
        for pol,out in G.frozen(k,w['x'][j],w['z'][j]).items():close(out,a[pol][j])
    metrics=pd.read_csv(R/'schedule_metrics.csv').set_index(['group','policy','mode'])
    gates=pd.read_csv(R/'schedule_gates.csv').set_index(['group','policy','mode','metric'])
    y=h.truth.map(B.codes).to_numpy(int)
    hist=F.history();base=U.read(A/'results/heldout.npz')
    for pol in POLS:
        assert np.array_equal(a[pol][:,:,3]>=0,usable)
        for m,p in zip(MODES,a[pol]):
            calls=p[:len(y)];full=base[pol+'__fixed_full'].copy();full[~hist.quality]=calls
            for group,t,v,tag in [('enrolled',y,calls,'sparse'),('combined',hist.truth.map(B.codes).to_numpy(int),full,'combined')]:
                d=U.metric(t,v)
                for key,val in d.items():close(float(val),float(metrics.loc[(group,pol,m),key]))
                for key,val in U.evaluate(d).items():assert val==gates.loc[(tag,pol,m,key),'passed']
    print('Verified',len(s),'attempt histories, frozen forecasts and',len(gates),'gate results',flush=True)
def audit():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    sources();roster();models();schedules()
if __name__=='__main__':audit()
