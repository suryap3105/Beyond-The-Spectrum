"""Gate D1. Frozen membership only. No training, scoring, or sealed event lookup."""
from pathlib import Path
import hashlib, json, subprocess, re, sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import scipy
from scipy.stats import norm,binom

assert __debug__ and Path.cwd()==Path(__file__).resolve().parent
base=Path('..')
host=base/'host_dev'
tail=base/'tail_physical'
conf=host/'confirmation'
cfg=Path('D1_CONFIG.json')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def git(d,*args):
    return subprocess.check_output(['git','-C',str(d),*args])
def read(p):return json.loads(p.read_bytes())
def committed(p,d=Path('.'),rev='HEAD'):
    assert git(d,'show',rev+':'+p.relative_to(d).as_posix())==p.read_bytes(),p
reg='7d534641bb81ebcea1a7d00aabb4846b4c06f424'
committed(cfg,rev=reg)
committed(Path('D1_PREREGISTRATION.md'),rev=reg)
committed(Path('d1.py'))
config=read(cfg)
par=config['D1_frame']
plan=config['G7']
for d,k in [(host,'host_commit'),(tail,'tail_commit')]:
    assert git(d,'rev-parse','HEAD').decode().strip()==config[k]
audit=dict(config=sha(cfg),registration=reg,implementation=git('.','rev-parse','HEAD').decode().strip(),
           versions=[sys.version,np.__version__,pd.__version__,pa.__version__,scipy.__version__],inputs={})
def pinned(p,h):
    assert sha(p)==h,p
    audit['inputs'][p.as_posix()]=h
    return p
def grab(s):
    p=conf/s
    r=p.parent/'receipt.json'
    committed(r,host,config['host_commit'])
    return pinned(p,read(r)['files'][p.name])

def guard():
    c=config['lock']
    r=read(pinned(base/c['receipt'],c['receipt_sha']))
    raw=pinned(base/c['ids'],c['ids_sha']).read_text().splitlines()
    assert raw==sorted(set(raw)) and len(raw)==r['parent_count']==956
    assert r['ids_sha256']==c['ids_sha'] and all(re.fullmatch('ZTF[0-9]{2}[a-z]{7}',i,re.I) for i in raw)
    assert [len(raw),r['Ibc'],len(raw)-r['Ibc']]==c['user_counts']
    assert r['registry_only']==c['registry_user'][0] and r['years']==[2024,2025]
    assert r['shared_ids']==r['shared_parents']==0 and r['metrics_run']==False
    ids={k.lower() for k in raw}
    roster=pd.read_csv(grab('identity/eligible.csv'))
    ir=read(conf/'identity/receipt.json')
    assert ir['no_locked_overlap'] and ir['locked']==len(ids) and ir['kept']==len(roster)==par['denominator']
    assert roster.oid.is_unique and roster.parent.is_unique and not roster[['parent','oid']].isna().any().any()
    assert not ids.intersection(roster.oid.str.strip().str.lower())
    assert not ids.intersection(roster.parent.str.strip().str.lower())
    clear=pd.read_csv(grab('identity/clearance.csv'))
    assert clear.eligible.tolist()==roster.groupby('year').size().tolist()
    assert (clear.lock_direct+clear.lock_alias).tolist()==clear.lock_sky.tolist()==[833,10,0]
    audit.update(locked=len(ids),prior_identity_audit=ir,exact_development_overlap=0,
                 alias_and_sky='inherited clearance, not a new lookup',lock_years=r['years'],
                 season_counts='unavailable',overlap_by_trigger=clear.to_dict('records'))
    return roster

def wil(x,n,coverage=.95):
    if not n:return [np.nan,np.nan]
    z=norm.ppf((1+coverage)/2)
    t=x/n
    m=(t+z*z/(2*n))/(1+z*z/n)
    h=z*np.sqrt((t*(1-t)+z*z/(4*n))/n)/(1+z*z/n)
    return [0 if x==0 else m-h,1 if x==n else m+h]

def band(i,k,p,b):
    w=plan['component_confidence']
    l,u=wil(i,k,w)
    a,c=wil(p,b,w)
    return l/c,u/a

def rate(x,n):
    return dict(x=x,n=n,fraction=x/n if n else np.nan,lo=wil(x,n)[0],hi=wil(x,n)[1])

def power():
    N,B,_=config['lock']['user_counts']
    a,b=plan['review_fraction']
    K=(2*a*N+b)//(2*b)
    target=B/N
    cut={v:next(i for i in range(K+1) if band(i,K,B,N)[0]>v) for v in (plan['primary'],plan['secondary'])}
    rr=[]
    for name,(x,n,p,m,scale) in zip(plan['scenarios'],[(29,62,109,2029,1),(29,62,109,2029,target/(109/2029)),(39,75,107,2764,1)],strict=True):
        v=np.array([x/n,*wil(x,n)])*scale
        q=v[0]
        ell,eu=band(x,n,p,m)
        for goal,c in cut.items():
            prob,pl,pu=binom.sf(c-1,K,v)
            left,right=binom.interval(.95,K,q)
            rr.append(dict(scenario=name,base_events=p,base_n=m,development_tp=x,development_reviews=n,
                development_enrichment=x/n/(p/m),dev_enrich_lo=ell,dev_enrich_hi=eu,projected_enrichment=q/target,
                locked_total=N,locked_ibc=B,K=K,goal=goal,needed=c,previous_lower=band(c-1,K,B,N)[0],
                passing_lower=band(c,K,B,N)[0],precision=q,prec_lo=v[1],prec_hi=v[2],
                expected=q*K,expected_lo=v[1]*K,expected_hi=v[2]*K,predict_lo=left,predict_hi=right,
                probability=prob,sensitivity_lo=pl,sensitivity_hi=pu))
    return pd.DataFrame(rr)

def frame(roster):
    fields=['idx','parent','year','source','n','sparse','admit','support','status','P0']
    q=pd.read_parquet(grab('lock/scores.parquet'),columns=fields)
    assert q.idx.tolist()==list(range(len(q)))
    assert q[['parent','year','source']].equals(roster[['parent','year','source']]) or q[['parent','year','source']].to_numpy().tolist()==roster[['parent','year','source']].to_numpy().tolist()
    y=pd.read_csv(grab('outcomes/labels.csv'))
    assert y[['parent','oid']].equals(roster[['parent','oid']]) and y.idx.tolist()==q.idx.tolist()
    assert y.kind.isin([0,1,2,3,4]).all() and y.kind.eq(1).sum()==par['ibc']
    q[['label','kind']]=y[['label','kind']]
    assert q['sparse'].eq(q.n.lt(par['sparse_lt'])).all()
    assert q.support.eq(q.status.eq('fit')).all()
    assert np.isfinite(q.P0).equals(q.support & q.admit) or np.array_equal(np.isfinite(q.P0),q.support & q.admit)
    members=pd.read_csv(grab('lock/queues.csv'),float_precision='round_trip')
    mem=members[(members.arm==par['arm']) & members.k.eq(25)].copy()
    assert mem.idx.is_unique and np.allclose(q.P0.loc[mem.idx],mem.score,rtol=1e-12,atol=1e-12)
    q['chosen']=q.idx.isin(mem.idx)
    q['ibc']=q.kind.eq(1)
    q['ia']=q.kind.isin([0,3])
    q['K']=q.year.map(dict(zip([2024,2025,2026],par['season_caps'])))
    q['best']=q.groupby('year').P0.rank(method='min',ascending=False)
    q['worst']=q.groupby('year').P0.rank(method='max',ascending=False)
    assert q.worst.le(q.K).eq(q.chosen).all()
    assert q.groupby('year').chosen.sum().tolist()==par['season_caps']
    q['gap']=q.worst-q.K
    q['margin_shortfall']=q.year.map(q[q.chosen].groupby('year').P0.min())-q.P0
    q['bin']=pd.cut(q.gap,[0,*[x[1] for x in par['bins'][:-1]],np.inf],labels=['1-25','26-50','51-100','101+'])
    q['lost']=q.ibc&q.support&q.admit&~q.chosen
    q['hit']=q.ibc&q.chosen
    q['control']=~q.ibc&q.chosen
    q['sel_ia']=q.ia&q.chosen
    assert [q[c].sum() for c in ['lost','hit','control','sel_ia']]==[73,29,33,19]
    prior=pd.read_csv(grab('results/queues.csv'))
    pooling=prior[(prior.arm==par['arm'])&(prior.k==25)&(prior.scope=='pooled')].iloc[0]
    assert np.allclose([pooling.enrichment_lo,pooling.enrichment_hi],band(q.hit.sum(),q.chosen.sum(),q.ibc.sum(),len(q)))
    audit['prior_primary']=pooling.to_dict()
    audit['boundary_ties']=int(((q.best<=q.K)&(q.worst>q.K)).sum())
    audit['lost_tied']=int((q.lost & (q.worst!=q.best)).sum())
    return q

def get_features(q):
    # Positive projection at the storage interface, same predicate contract as
    # confirmation/physical.py. No full-frame read, mixture index scan in Python,
    # shared table hash, or outside-row return. Parquet is not physical isolation.
    w=q.loc[q.chosen|q.lost].copy()
    keys=w.parent.tolist()
    assert len(keys)==len(set(keys))==135 and w.support.all() and w.admit.all()
    assert set(keys)<=set(pd.read_csv(grab('identity/eligible.csv')).parent)
    import joblib
    recipe=pinned(tail/'E/fit/P0prime.joblib','1db27cf5f606b163fa0f7515fa4b8e232f103add34ff1263ae7c98c37253f0aa')
    columns=joblib.load(recipe)['cols']
    assert len(set(columns))==len(columns)==par['n_features']
    source=ds.dataset(str(base/'risk_control/run/physical_90.parquet'),format='parquet')
    want=['free_'+c for c in columns]
    assert [s for s in source.schema.names if s.startswith('free_') and s!='free_status']==want
    table=source.to_table(columns=['parent','free_status']+want,filter=ds.field('parent').isin(keys),use_threads=False)
    assert table.num_rows==len(keys) and set(table['parent'].to_pylist())==set(keys)
    f=table.to_pandas(ignore_metadata=True).set_index('parent').loc[keys]
    assert f.free_status.eq('fit').all()
    audit.update(projection_sha256=hashlib.sha256(f.to_csv(lineterminator='\n').encode()).hexdigest(),
        projection_n=len(f),feature_order=columns,projection='day 90 blind fields, cleared positive list only')
    x=f[want].replace([np.inf,-np.inf],np.nan).copy()
    x.columns=columns
    x.index=w.index
    visits=pd.read_parquet(grab('prefix/lightcurves.parquet'),columns=['idx','t','band'])
    assert visits.groupby('idx').size().reindex(q.idx,fill_value=0).tolist()==q.n.tolist()
    gap=visits.sort_values(['idx','t']).groupby('idx').t.diff()
    g=gap.groupby(visits.idx)
    w['span_days']=visits.groupby('idx').t.agg(lambda a:a.max()-a.min())
    w['median_gap_days']=g.median()
    w['max_gap_days']=g.max()
    w['band_count']=visits.groupby('idx').band.nunique()
    w=pd.concat([w,x],axis=1)
    return w,columns

def rollup(q):
    out=[]
    def tab(scope,part,measure,count,n):
        out.append(dict(scope=scope,group=part,measure=measure,**rate(int(count),int(n))))
    for col in ['pooled','year','source','sparse','label']:
        for key,z in ([('all',q)] if col=='pooled' else q.groupby(col)):
            b=z[z.ibc]
            if len(b):
                for name,v in [('admitted',b.admit),('supported_regardless_of_admission',b.support),
                        ('admitted_supported',b.admit & b.support),('lost_at_gate',~b.admit),
                        ('admitted_no_support',b.admit & ~b.support),('below_cutoff',b.lost),('reviewed_ibc',b.hit)]:
                    tab(col,key,name,v.sum(),len(b))
            if col!='label':
                tab(col,key,'prevalence',len(b),len(z))
                tab(col,key,'reviewed',z.chosen.sum(),len(z))
                tab(col,key,'precision',z.hit.sum(),z.chosen.sum())
                tab(col,key,'share_of_eligible_ibc_below',z.lost.sum(),z.lost.sum()+z.hit.sum())
    for flag in ['lost','control','hit','sel_ia']:
        z=q[q[flag]]
        for col in ['year','source','sparse','label','kind']:
            for k,n in z.groupby(col).size().items():tab(flag,col,k,n,len(z))
    z=q[q.lost]
    tab('lost','all','within50',(z.gap<=50).sum(),len(z))
    tab('lost','all','within100',(z.gap<=100).sum(),len(z))
    tab('control','all','Ia',q.sel_ia.sum(),q.control.sum())
    for col in ['pooled','year','source','sparse','label']:
        for key,a in ([('all',z)] if col=='pooled' else z.groupby(col)):
            for k,n in a.groupby('bin',observed=False).size().items():tab('distance_'+col,key,k,n,len(a))
    return pd.DataFrame(out)
