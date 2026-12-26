"""Use the historical identifier-only projection and transitive graph. Suppress all excluded identities."""
from base import *
import sys
from collections import Counter
C=D/'confirmation'
def register():
    for n in ['CONFIG.json','PREREGISTRATION.md']:tracked(C/n,'68a4d7f')
    for f in C.glob('*.py'):tracked(f)
    tracked(D/'H2_CONFIRMATORY_DRAFT.md','ceb2e10b')
    f=read(D/'eligibility/freeze.json')
    assert subprocess.check_output(['git','-C',str(T),'rev-parse','HEAD']).decode().strip()==f['gate_E']
    for path,key in [('E_CONFIG.json','P0prime_config'),('E/fit/P0prime.joblib','P0prime')]:pinned(T/path,f[key])
    for x,h in f['r1_weights'].items():pinned(R/x,h)
    for x,k in [('protocol','r1_protocol'),('thresholds','r1_thresholds')]:pinned(R/(x+'.json'),f[k])
    assert read(R/'thresholds.json')['decisions']==f['r1_locked_receipt_hash']
    for k in ['a_spp','host_scores','a_svi']:
        r=read(D/k/'receipt.json')
        for n,h in r['files'].items():pinned(D/k/n,h)
    for n,h in read(C/'selection.json')['hashes'].items():pinned(D/n,h)
    return f
def main():
    f=register()
    sys.path.insert(0,str(T/'F'))
    for s in ['guard.py','identities.py']:
        assert subprocess.check_output(['git','-C',str(T),'show','HEAD:F/'+s])==(T/'F'/s).read_bytes()
    import identities as u
    cfg=read(pinned(T/'F_CONFIG.json',u.CONFIG))['identity']
    sealed,bts=u.identity_list(cfg)
    g=u.Graph()
    g.ingest('BTS',bts)
    files=['ibc_comparison/early/objects.csv','ibc_comparison/extended/objects.csv',
        'ibc_comparison/direct/rare_training.csv','v10/features/cohort.csv']+cfg['alias_tables']
    for pat in cfg['additional_alias_globs']:
        files.extend(sorted(x.relative_to(BASE).as_posix() for x in BASE.glob(pat)
                  if 'v11' not in x.as_posix().lower() and '/g7/' not in x.as_posix().lower()))
    for path in dict.fromkeys(files):g.ingest(path,u.project_csv(path))
    m=pd.read_parquet(R/'parents.parquet',columns=['parent','oid','year','role','source']).reset_index()
    assert m.parent.is_unique
    m['manifest_row']=m.index+1
    old=m[m.year<2024]
    assert len(old)==4303
    x=m[m.year.isin([2024,2025,2026])].copy()
    assert x.role.eq('outer').all() and len(x)+len(old)==len(m)
    g.ingest('parents',m[['parent','oid']].fillna(''))
    # The fitted info tables omit coordinates. Use the original archive_fit identity projections.
    b=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv',usecols=['ZTFID','IAUID','RA','Dec'],dtype=str)
    b=b[b.ZTFID.isin(x.oid)].copy()
    g.ingest('BTS raw',b.rename(columns={'ZTFID':'oid'}))
    b['ra']=b.RA.map(lambda z:u.angle(z,True))
    b['dec']=b.Dec.map(u.angle)
    b=b.rename(columns={'ZTFID':'oid'})
    v=pd.read_csv(BASE/'v10/features/cohort.csv',usecols=['parent','object_id','ra','dec'],float_precision='round_trip').rename(columns={'object_id':'oid'})
    positions=[]
    for sub,src in [('automatic',b),('direct/transfer',v)]:
        path=BASE/'ibc_comparison'/sub/'info.parquet'
        z=pd.read_parquet(path,columns=['parent','oid']).reset_index()
        z=z[z.parent.isin(x.parent)]
        if sub=='automatic':
            z=z.merge(src,on='oid')
            z=z[z.parent.map(u.tidy)==z.IAUID.map(u.tidy)]
        else:z=z.merge(src,on=['parent','oid'])
        positions.append(z[['parent','oid','ra','dec']])
        g.ingest(sub,positions[-1])
    pos=pd.concat(positions).drop_duplicates()
    pos=pos.drop_duplicates('parent',keep=False)
    x=x.merge(pos,how='left',on=['parent','oid'],validate='1:1')
    g.grouped()
    key=lambda a:g.get(u.tidy(a))
    sr=set(map(key,sealed.oid))
    assert len(sr)==956 and sr==set(map(key,sealed.parent))
    prev=set(map(key,old.parent))
    roles={k:set(map(key,v.parent)) for k,v in old.groupby('role')}
    assert all(g.xy[k] for k in prev) and not sr&prev
    cnt=Counter(map(key,x.parent))
    si,pi,ci=[u.index_points(g,q) for q in (sr,prev,cnt)]
    raw=set(map(u.tidy,sealed.oid))|set(map(u.tidy,sealed.parent))
    rows=[]
    for r in x.itertuples():
        k=key(r.parent)
        pts=g.xy[k]
        keys=g.ident[k]
        near,ring=u.geometry(pts,si,1.5,3)
        p,p2=u.geometry(pts,pi,1.5,3)
        a,a2=u.geometry(pts,ci,1.5,3)
        direct=bool(u.row_keys(r)&raw)
        flags=dict(lock_direct=direct,lock_alias=k in sr and not direct,lock_sky=bool(near),lock_ring=bool(ring),
            earlier_alias=k in prev,earlier_sky=bool(p),earlier_ring=bool(p2),
            duplicate=cnt[k]>1 or bool((a|a2)-{k}),
            missing=not (u.tns.fullmatch(u.tidy(r.parent)) and u.ztf.fullmatch(u.tidy(r.oid)) and u.sky(r.ra,r.dec) and pts and key(r.oid)==k),
            ambiguous=sum(bool(u.tns.fullmatch(s)) for s in keys)>1 or sum(bool(u.ztf.fullmatch(s)) for s in keys)>1 or u.spread(pts,3))
        rows.append(dict(year=r.year,**flags,eligible=not any(flags.values())))
    audit=pd.DataFrame(rows)
    ok=x.loc[audit.eligible].reset_index(drop=True)
    assert len(ok)>0 and not audit[audit.eligible].drop(columns=['eligible','year']).any().any()
    out=C/'identity';out.mkdir()
    summ=audit.groupby('year').sum().astype(int)
    summ.insert(0,'screened',audit.groupby('year').size())
    write(out/'clearance.csv',summ.reset_index())
    write(out/'eligible.csv',ok)
    write(out/'sources.csv',pd.DataFrame(u.sources))
    write(out/'reasons.csv',audit.groupby(list(audit)).size().rename('n').reset_index())
    seal(out,locked=956,prior=len(old),roles={k:len(v) for k,v in roles.items()},kept=len(ok),raw=len(x),no_locked_overlap=True)
    print(summ.to_string())
if __name__=='__main__':main()
