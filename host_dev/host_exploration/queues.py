"""Only H1 and H2 are ranked. Prior references and draws are read verbatim."""
from confirmation.lock import C,D,git,digest,tracked,read,pinned,seal,verify,write,pd,np,K,YRS,capacities
E=D/'host_exploration'
REV='17f48276d3bbe512ea40dbadf3f7b5da3a40a7c6'
CFG='d0d53fd9a0eca492bb0f14350819172de6ae2b3edea96a15f5b9cbb5599142cd'
def guard():
    for f in ['CONFIG.json','PLAN.md']:tracked(E/f,REV)
    cfg=read(pinned(E/'CONFIG.json',CFG))
    for p in E.glob('*.py'):tracked(p)
    # git diff with a commit also covers unstaged tracked changes
    assert git('diff','--name-only',cfg['baseline'],'--diff-filter=MDTRC','--').strip()==b''
    pinned(C/'CONFIG.json',cfg['parent_config'])
    pinned(C/'prefix/coordinates.csv',cfg['coordinates'])
    for folder in ['identity','prefix','lock','scores_P0','results','outcomes']:verify(C/folder)
    a=pd.read_parquet(C/'prefix/eligible.parquet')
    q=pd.read_parquet(C/'lock/scores.parquet')
    ids=pd.read_csv(C/'identity/eligible.csv')
    assert len(q)==cfg['n']==len(ids) and ids.parent.equals(q.parent) and q.parent.is_unique and ids.oid.equals(a.oid)
    assert np.array_equal(q.idx,np.arange(len(q)))
    for key in ['parent','year','idx','n','admit','sparse']:assert q[key].equals(a[key])
    assert np.array_equal(pd.read_parquet(C/'scores_P0/raw.parquet').support,q.support)
    return cfg,q
def check_features():
    cfg,q=guard()
    receipt=verify(C/'hosts')
    f=pd.read_parquet(C/'hosts/features.parquet')
    assert f.parent.equals(q.parent) and f.idx.equals(q.idx)
    assert f.timely.all() and not f.ps1_overlap.any()
    for field in ['SDSS_DR14_release','PS1_DR1_release','TwoMRS_release','PS1_STRM_release']:
        assert (f.trigger_utc.dt.floor('D')>pd.to_datetime(f[field])).all()
    dated=f.method.eq('SDSS_dated')
    photo=f.method.eq('PS1_STRM')
    assert (dated|photo).equals(f.redshift.notna())
    assert f.loc[dated,'spec_mjd'].notna().all() and f.loc[dated,'gal_spectrum'].notna().all()
    assert (pd.to_datetime(f.spec_mjd[dated],unit='D',origin='1858-11-17')<f.trigger_utc[dated].dt.floor('D')).all()
    assert (f.redshift[dated]==f.dated_z[dated]).all() and (f.redshift[photo]==f.photo_z[photo]).all()
    assert f.photo_err[photo].between(0,.1,inclusive='right').all() and f.photo_z[photo].between(.001,1).all()
    assert not f.loc[~f.associated,['gr','luminosity','dlr','redshift','peak_abs']].notna().any().any()
    assert f.missing_host.eq((~f.associated).astype(int)).all()
    assert f.peak_abs.notna().equals(f.redshift.notna()) and (f.peak_err[f.redshift.notna()]>0).all()
    assert set(q.year)==set(YRS)
    return cfg,q,f
def queue():
    cfg,q,f=check_features()
    verify(C/'scores_hosts')
    z=pd.read_parquet(C/'scores_hosts/raw.parquet')
    assert z.idx.equals(q.idx) and (q.support==z.support).all()
    assert (q.status==z.status).all()
    draw=np.load(C/'lock/memberships.npz')['sample']
    assert draw.shape==(20001,len(q)) and set(draw[0])==set(q.idx)
    out=E/'lock';out.mkdir()
    picks={};ledger=[]
    scores=z.copy()
    for n in cfg['arms']:
        assert np.array_equal(np.isfinite(z[n]),q.support)
        scores[n]=z[n].where(q.admit)
        assert np.array_equal(scores[n].notna(),q.P0.notna())
        cols={k:[] for k in K}
        for y in YRS:
            ids=draw[:,q.year.to_numpy()[draw[0]]==y]
            assert (q.year.to_numpy()[ids]==y).all()
            caps=capacities(y)
            v=scores[n].to_numpy()
            blocks={k:[] for k in K}
            for i in range(0,len(draw),128):
                ix=ids[i:i+128];s=v[ix]
                order=np.argsort(-s,kind='stable',axis=1)[:,:max(caps.values())+1]
                top=np.take_along_axis(s,order,axis=1)
                key=np.take_along_axis(ix,order,axis=1)
                for k,m in caps.items():
                    floor=np.nan_to_num(top[:,m,None],nan=-np.inf)
                    blocks[k].append(np.where(top[:,:m]>floor,key[:,:m],-1))
            for k in K:
                rr=np.vstack(blocks[k]);cols[k].append(rr)
                actual=rr[0][rr[0]>=0]
                assert q.admit[actual].all() and q.support[actual].all() and len(set(actual))==len(actual)
                for rank,j in enumerate(actual,1):ledger.append(dict(arm=n,k=k,year=y,rank=rank,idx=j,score=v[j]))
        for k in K:picks[n+'_'+str(k)]=np.hstack(cols[k])
    scores.to_parquet(out/'scores.parquet',index=False)
    write(out/'queues.csv',pd.DataFrame(ledger))
    np.savez_compressed(out/'memberships.npz',**picks)
    seal(out,exploration=REV,explore_config=CFG,prior_memberships=digest(C/'lock/memberships.npz'),
        parents=len(q),rankable=int(q.P0.notna().sum()),draws=len(draw)-1)
    print('New arms only',len(q),q.P0.notna().sum(),len(ledger))
if __name__=='__main__':queue()
