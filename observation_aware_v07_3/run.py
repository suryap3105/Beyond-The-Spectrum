"""Deterministic local build, verification and clean replay. Run with -I -B."""
import sys,os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ.pop('OANET_INPUTS',None)
sys.path.insert(0,os.path.dirname(os.path.realpath(__file__)))
from core import *
import subprocess,platform,tempfile,importlib.metadata,shutil
SIG=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
base=W/'v10_n7_baseline'
result=D/'results'
def require_index(root,index,expected):
    need(sha(index)==expected,'pin mismatch '+str(index))
    entries={}
    for line in index.read_text(encoding='utf-8').splitlines():
        h,k=line.split('  ',1);p=root/k
        need(p.resolve().is_relative_to(root.resolve()) and k not in entries and sha(p)==h,'integrity '+str(p))
        entries[k]=h
    return entries
def parents():
    need(sha(T/'manifest.sha256')=='58c09a80025b618e110ce2ca90cbf3c65d40064a1d6acee3873f25038368e34e' and load(T/'seal.json')['key']=='32b6862e23c5deaf24c7a795261e6064ab9fdf95a0dedb567d51946c2473df83','0.7.2')
    subprocess.run([sys.executable,'-I','-B','-X','utf8',str(T/'run.py'),'verify'],check=True)
    count=len(require_index(base,base/'verification/sha256_manifest.txt','ddbb02ccf377604be3f79707a3ea3ef706a9e6c0b51d5b4db759ad6bd47fe5c4'))
    for k in (V,V.with_name(V.name+'_followup'),A,R,T):
        need(k.is_dir(),str(k))
    for k,h in load(D/'archived.json').items():need(sha(W/k)==h,'archive drift '+k)
    return dict(frozen_baseline=count,release_072=len((T/'manifest.sha256').read_text().splitlines()),earlier_entries=712,archive_inputs=len(load(D/'archived.json')))
def generate(out):
    import registry,phase,observations,infrared,benchmark,review,population,compare,report
    for fun in [registry.build,infrared.ztf,phase.targets,observations.clock,benchmark.build,review.build,observations.hosts,compare.comparison]:
        print(fun.__module__,fun.__name__,flush=True)
        res=fun(out)
        if fun is registry.build:reg,hosts,pairs=res
    key=population.graph(out,reg,hosts,pairs)
    population.feasibility(out,reg,key)
    report.build(out)
def inventory():
    return {p.relative_to(D).as_posix():sha(p) for p in sorted(D.rglob('*')) if p.is_file() and
        p.relative_to(D).parts[0] not in ('work','.git','__pycache__') and p not in (D/'seal.json',D/'manifest.sha256')}
def sign(cmd):subprocess.run([str(SIG),'-I','-B',str(D/'sign.py'),cmd],check=True)
def reproduce():
    with tempfile.TemporaryDirectory(prefix='oanet073_') as tmp:
        temp=Path(tmp)
        subprocess.run([sys.executable,'-I','-B','-X','utf8',str(D/'run.py'),'_child'],check=True,cwd=temp,env=dict(os.environ,OANET_REPLAY='1'))
        compare(files(result),files(temp/'rebuild'))
def compare(a,b):
    need(a==b,'output mismatch '+str([k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)][:12]))
def main(action):
    if action=='_child':
        need(os.environ.get('OANET_REPLAY')=='1' and not any(Path.cwd().iterdir()),'empty replay directory')
        generate(Path.cwd()/'rebuild');return
    need(action in ['build','verify','test','replay','seal'],'unknown action')
    sealed=(D/'seal.json').exists()
    if action in ('build','seal'):need(not sealed and not (D/'manifest.sha256').exists(),'immutable')
    if sealed:
        sign('verify')
        index={k:h for h,k in [x.split('  ',1)for x in (D/'manifest.sha256').read_text().splitlines()]}
        compare(index,inventory())
    elif action=='verify':raise ValueError('no signed inventory')
    upstream=parents()
    if action=='build':
        need(not result.exists(),'output exists')
        generate(result)
    import checks
    tests=checks.run(result)
    outputs=files(result)
    print('checks',len(tests),'outputs',len(outputs),upstream,flush=True)
    if action in ('replay','seal'):
        reproduce()
        print('Offline replay identical',len(outputs),flush=True)
    if action=='seal':
        need(upstream==parents(),'predecessor drift')
        save(D/'verification.json',dict(author='Surya',python=platform.python_version(),upstream=upstream,checks=tests,
            deps={k:importlib.metadata.version(k) for k in ('numpy','scipy','astropy')},replayed=len(outputs),mismatches=[],outputs=outputs,technical_only=True))
        body=inventory()
        write(D/'manifest.sha256','\n'.join(h+'  '+k for k,h in body.items()))
        sign('seal');sign('verify');compare(body,inventory())
    if sealed:
        v=load(D/'verification.json')
        need(v['outputs']==outputs and v['checks']==tests and v['upstream']==upstream and v['replayed']==len(outputs),'verification record')
    if (D/'seal.json').exists():print('Inventory',sha(D/'manifest.sha256'))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'verify')
