from s_roster import *
import pyarrow.dataset as ds
import io,sys
target=Path('inputs')
def reference():
    d.guard()
    p=pd.read_parquet(d.grab('prefix/eligible.parquet'),columns=['idx','parent','year','admit','n'])
    w=pd.read_parquet(d.grab('lock/scores.parquet'),columns=['idx','parent','year','support','admit','n'])
    assert w[p.columns].equals(p)
    a=pd.read_parquet(d.grab('prefix/lightcurves.parquet'),columns=['idx','band'])
    assert a.groupby('idx').size().tolist()==p.n.tolist()
    w['two_band']=a.groupby('idx').band.nunique().eq(2)
    w=w[w.year.isin([2024,2025])].copy()
    assert len(w)==1670
    rows=[]
    gen=np.random.default_rng(1472026)
    for label,g in [('pooled',w),*w.groupby('year')]:
        n=len(g)
        for key in ['two_band','support','admit']:
            x=int(g[key].sum())
            rows.append(dict(period=label,metric=key,x=x,n=n,value=x/n,lo=d.wil(x,n)[0],hi=d.wil(x,n)[1]))
        q=g.n.to_numpy()
        def stat(x):
            return np.vstack([np.mean(x,axis=1),np.quantile(x,[.25,.50,.75],axis=1)]).T
        draws=np.concatenate([stat(gen.choice(q,size=(200,n))) for _ in range(100)])
        for j,k in enumerate(['mean_n','q25_n','median_n','q75_n']):
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            rows.append(dict(period=label,metric=k,x=None,n=n,value=stat(q[None,:])[0,j],lo=lo,hi=hi))
    tab=pd.DataFrame(rows)
    print(tab.head(7).to_string(index=False))
    csv(Path('STAGE1_REFERENCE.csv'),tab)
    save(Path('STAGE1_REFERENCE.json'),dict(sha256=d.sha(Path('STAGE1_REFERENCE.csv')),n=len(w),
        fit=int(w.support.sum()),admit=int(w.admit.sum()),identity_hash=d.sha(d.conf/'identity/eligible.csv'),
        test='abs(1670 * x - 956 * reference) * 10 > 956 * 1670 stops',outcomes=False,implementation=d.audit['implementation']))
def limited_csv(p,parents,key):
    # Parent or event identifier in column 0. Avoid parsing any other record.
    ids={x.encode() for x in parents}
    with p.open('rb') as f:
        header=f.readline()
        assert header.split(b',')[0].decode('utf-8-sig')==key
        rows=b''.join(x for x in f if x.split(b',',1)[0] in ids)
    return pd.read_csv(io.BytesIO(header+rows))
def profile(q):
    tables=[]
    for file in ['tns','additional_tns']:
        z=limited_csv(d.base/f'oanet_0.9/confirmation/{file}.csv',q.parent,'parent')
        print(file,z.kind.value_counts().to_dict())
        tables.append(z[['parent','kind','utc','type']].copy())
    z=pd.concat(tables).drop_duplicates()
    print('report samples',z[['kind','type']].drop_duplicates().head(9).to_dict('records'))
    h=limited_csv(d.base/'v10/features/cohort.csv',q.oid[q.oid.ne('')].dropna(),'object_id')
    h=h.merge(q[['oid','parent']],left_on=['object_id','parent'],right_on=['oid','parent'],validate='1:1')
    print('release witnesses',int(h.label_available_mjd.notna().sum()))
    return z,h[['parent','label_available_mjd','subtype']]
def prep():
    d.guard()
    r=d.read(out/'roster.json')
    for f,h in r['hashes'].items():d.pinned(out/f,h)
    q=pd.read_csv(out/'roster.csv',float_precision='round_trip',keep_default_na=False)
    q.start=pd.to_numeric(q.start,errors='coerce')
    assert q.parent.is_unique and q.manifest_row.is_unique and len(q)==r['eligible']
    q=q.set_index('parent',verify_integrity=True)
    a=pd.read_parquet(d.grab('prefix/eligible.parquet')).set_index('parent')
    assert set(a.index)==set(q.index[q.year>=2024])
    q.loc[a.index,'start']=a.start
    assert q.start.notna().all()
    q['trigger']=pd.Timestamp('1858-11-17')+pd.to_timedelta(q.start,unit='d')
    assert (q.trigger.dt.year==q.year).all()
    q=q.sort_values(['start','manifest_row'])
    def limited(s,cols):
        dataset=ds.dataset(str(R/s),format='parquet')
        t=dataset.to_table(columns=['parent']+cols,filter=ds.field('parent').isin(q.index.tolist()),use_threads=False)
        assert t.num_rows==len(q) and set(t['parent'].to_pylist())==set(q.index)
        return t.to_pandas(ignore_metadata=True).set_index('parent',verify_integrity=True).loc[q.index]
    v=limited('features_90.parquet',['n','bands','peak','span'])
    assert v.bands.isin([1,2]).all() and v.n.ge(1).all()
    q=q.join(v)
    q['sparse']=q.n.lt(14)
    cols=d.read(Path('results/receipt.json'))['feature_order']
    x=limited('physical_90.parquet',['free_status']+['free_'+k for k in cols])
    q['status']=x.pop('free_status')
    q['supported']=q.status.eq('fit')
    x.columns=cols
    x=x.replace([np.inf,-np.inf],np.nan)
    assert len(cols)==94 and q.loc[a.index,'n'].eq(a.n).all()
    assert q.loc[a.index,'supported'].tolist()==pd.read_parquet(d.grab('lock/scores.parquet'),columns=['support']).support.tolist()
    early_gate=pd.read_parquet(verify(d.tail/'E/outer_scores/locked.parquet'),columns=['manifest_row','n','admit','combined_blind_admit','free_status']).set_index('manifest_row')
    assert early_gate.admit.eq(early_gate.combined_blind_admit).all()
    q['admit']=q.manifest_row.map(early_gate.admit)
    q.loc[a.index,'admit']=a.admit
    assert q.admit.notna().eq(q.year.ge(2021)).all()
    q['admit']=q.admit.eq(True)
    t=q.year.between(2021,2023)
    assert (q.loc[t,'status']==q.manifest_row[t].map(early_gate.free_status)).all()
    assert (q.loc[t,'n']==q.manifest_row[t].map(early_gate.n)).all()
    h=['redshift','sigma_z','peak_abs','peak_err','gr','luminosity','dlr']
    hs=pd.concat([pd.read_parquet(verify(f)) for f in [d.host/'leak/host_features.parquet',d.conf/'hosts/features.parquet']],ignore_index=True)
    hs=hs.set_index('parent',verify_integrity=True)
    assert set(q.index[q.year.ne(2020)])<=set(hs.index)
    hs=hs.reindex(q.index)
    dated=hs.spec_mjd.notna()
    assert (hs.spec_mjd[dated]<np.floor(q.start[dated])).all()
    assert hs.loc[q.year.ge(2021),'timely'].eq(True).all()
    assert hs.loc[q.year.eq(2020),h].isna().all().all()
    q['host_source']=hs.method.fillna('unqueried_2020')
    q['host_timely']=hs.timely.eq(True)
    y=pd.read_csv(verify(d.host/'audit/class_ledger.csv')).set_index('parent')
    q['kind']=y.family.map({'other_Ia':0,'Ibc':1,'IIb':2,'peculiar_Ia':3,'other_II':4})
    q.loc[a.index,'kind']=pd.read_csv(d.grab('outcomes/labels.csv')).set_index('parent').kind
    cfg=d.read(R/'thresholds.json')
    cal=pd.read_csv(d.pinned(R/'calibration_truth.csv',cfg['truth'])).set_index('parent')
    code0=code(d.tail/'E/common.py')
    env={}
    exec(code0[code0.index('def group('):code0.index('def role_labels(')],env)
    b=q.year.eq(2020)
    q.loc[b,'kind']=cal.loc[q.index[b]].label.map(env['group'])
    assert q.kind.isin(range(5)).all()
    q.kind=q.kind.astype(int)
    z,ver=profile(q.reset_index())
    print(q.groupby('year').agg(n=('year','size'),support=('supported','sum'),admitted=('admit','sum'),last=('trigger','max')).to_string())
    target.mkdir()
    for nm,tbl in [('parents',q),('physical',x),('host',hs[h]),('evidence',z),('release',ver)]:
        tbl.to_parquet(target/(nm+'.parquet'))
    save(target/'receipt.json',dict(d.audit,rows=len(q),files={p.name:d.sha(p) for p in target.glob('*.parquet')}))
if __name__=='__main__':
    for nm in ['s_roster.py','s_inputs.py','S_INPUTS.md','S_IDENTITY.md']:d.committed(Path(nm))
    if sys.argv[1]=='reference':reference()
    elif sys.argv[1]=='prepare':prep()
