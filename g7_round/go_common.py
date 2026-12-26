"""Release control. No science inputs are read on import."""
from pathlib import Path
import json,sys,os,hashlib,ast,subprocess,datetime
from functools import lru_cache
ROOT=Path.cwd()
BASE=ROOT.parent
R=BASE/'risk_control'
H=BASE/'host_dev'
C=H/'confirmation'
I=BASE/'ibc_comparison'
P=BASE/'tail_physical'
Q=Path('release')
A=Q/'blind'
W=Q/'queues'
B=Q/'outcomes'
GO='16a3dbf6d457dfc1390c6242f147aca2e4d71e9c'
S='72ccf37e0580ff596ad3e5021f0f4a5a90f3ba2a'
def git(*args):
    return subprocess.check_output(['git',*args]).strip().decode()
def head():return git('rev-parse','HEAD')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def pin(p,h):
    assert sha(p)==h,str(p)
    return Path(p)
def save(p,v):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(v,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
@lru_cache(None)
def inventory(rev):
    rows=git('ls-tree','-r',rev).splitlines()
    return {row.split('\t',1)[1]:row.split('\t',1)[0].split()[-1] for row in rows}
def commit_file(p,rev='HEAD'):
    p=Path(p)
    content=p.read_bytes()
    if p.suffix in ('.md','.py','.json','.csv','.sql','.txt'):content=content.replace(b'\r\n',b'\n')
    oid=hashlib.sha1(('blob %d\0'%len(content)).encode()+content).hexdigest()
    assert inventory(rev)[p.as_posix()]==oid,str(p)
def code(p):return Path(p).read_text(encoding='utf-8-sig')
def functions(p,names,env):
    tree=ast.parse(code(p))
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(tree.body)==len(names)
    exec(compile(tree,str(p),'exec'),env)
    return env
def stamp():
    return dict(commit=head(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
def frozen():
    assert ROOT.name=='g7_round' and __debug__
    commit_file('G7_GO.md',GO)
    for p in ['D1_CONFIG.json','adapter_receipt.json','freeze/receipt.json','STAGE1_REFERENCE.csv','G7_PROTOCOL.md','G7_PROTOCOL_DRAFT.md','S_CONFIG.json','S_PREREGISTRATION.md']:
        commit_file(p,S)
    commit_file('go_common.py')
    commit_file(Path(sys.argv[0]).name)
    r=read('adapter_receipt.json')
    for k,v in r['dependency_hashes'].items():pin(k,v)
    card=read('freeze/config.json')
    fr=read('freeze/receipt.json')
    assert fr['config_sha256']==sha('freeze/config.json') and card['selected']=='C2'
    pin('freeze/candidate.joblib',fr['model_sha256'])
    rr=r['prior_hashes']
    pin(P/'E/fit/P0prime.joblib',rr['P0prime'])
    for k,v in rr['r1_weights'].items():pin(R/'run'/k,v)
    for k in ['thresholds','protocol']:pin(R/'run'/(k+'.json'),rr['r1_'+k])
    assert card['gate']['blind_day90']==read(R/'run/protocol.json')['cuts']['90']
    assert read(C/'release.json')['booster']==sha(C/'public.txt')
    return card
def manifest():
    a=read('D1_CONFIG.json')['lock']
    receipt=read(pin(BASE/a['receipt'],a['receipt_sha']))
    ids=pin(BASE/a['ids'],a['ids_sha']).read_text().splitlines()
    assert a['ids_sha']==receipt['ids_sha256'] and len(ids)==len(set(ids))==receipt['parent_count']==956
    assert not receipt['shared_ids'] and not receipt['shared_parents'] and receipt['years']==[2024,2025]
    return sorted(ids),receipt
def lock_path():
    ids,r=manifest()
    return pin(BASE/'oanet_0.8/data/processed/sealed.parquet',r['sealed_sha256'])
def seal(d,**kw):
    files={f.name:sha(f) for f in d.iterdir() if f.is_file()}
    save(d/'receipt.json',dict(**stamp(),files=files,**kw))
def verify(d,committed=True):
    f=d/'receipt.json'
    if committed:commit_file(f)
    r=read(f)
    for k,v in r['files'].items():
        pin(d/k,v)
        if committed:commit_file(d/k)
    return r
def interval(x,n,conf=.95):
    from statistics import NormalDist
    if not n:return [None]*3
    t=NormalDist().inv_cdf(.5+conf/2)
    p=x/n; d=1+t*t/n; c=(p+t*t/(2*n))/d
    w=t*((p*(1-p)+t*t/(4*n))/n)**.5/d
    return [float(p),max(0.,float(c-w)),min(1.,float(c+w))]
