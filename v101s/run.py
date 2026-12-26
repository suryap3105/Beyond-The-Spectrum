"""Offline replay of V10.1S. All paths remain relative to the local project root."""
import sys,hashlib,os,subprocess,json,platform,tempfile
from pathlib import Path
from importlib.metadata import version
P=Path(__file__).resolve().parent;ROOT=P.parent;M=P/'reproduction.json'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(name):
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    subprocess.run([sys.executable,'-B','-u',str(P/name)],check=True,cwd=ROOT,env=env)
def inventory():
    files=[p for p in P.rglob('*') if p.is_file() and p!=M and '__pycache__' not in p.parts]
    files.extend(ROOT/name for name in json.loads((P/'results/design_seal.json').read_text())['sha256'])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}
def check():
    record=json.loads(M.read_text())['sha256']
    for name,num in record.items():
        if sha(ROOT/name)!=num:raise ValueError('Changed study file '+name)
    for seal in ('design_seal','forecast_seal','outside_seal','joint_seal'):
        for name,digest in json.loads((P/'results'/(seal+'.json')).read_text())['sha256'].items():
            if record.get(name)!=digest:raise ValueError('Changed sealed file '+name)
    for base in ('v101_102r','v101_102d'):
        p=ROOT/base
        for name,digest in json.loads((p/'reproduction.json').read_text())['sha256'].items():
            if sha((ROOT if base=='v101_102d' else p)/name)!=digest:raise ValueError('Changed upstream dependency '+name)
    print('Verified',len(record),'digests, all four study seals and both prior manifests')
def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if mode in ['verify','audit']:
        check()
        if mode=='audit':
            run('audit.py')
            run('final_check.py')
    elif mode=='seal':
        if M.exists():raise FileExistsError('Already sealed')
        (P/'design_files.json').write_text(json.dumps(list(json.loads((P/'results/design_seal.json').read_text())['sha256']),indent=2))
        record=dict(python=platform.python_version(),packages={k:version(k) for k in ['numpy','scipy','pandas','astropy','joblib','numba','lightgbm','scikit-learn']},sha256=inventory())
        with M.open('x') as f:json.dump(record,f,indent=2)
        check()
    elif mode=='rebuild':
        if M.exists() or (P/'results').exists():raise FileExistsError('Use a separate copy with no V10.1S outputs')
        for name in ['frame','linkage','form','views']:run(name+'.py')
        # Use the same file list as the original lock. The subsequent auxiliary catalogue is a different stage.
        files=json.loads((P/'design_files.json').read_text())
        (P/'results/design_seal.json').write_text(json.dumps(dict(sha256={k:sha(ROOT/k) for k in files}),indent=2))
        for name in ['experiment','report_s','additive','stability','field_gaps','independent_frame','broker_s','extension','audit','final_check']:run(name+'.py')
    else:raise ValueError('Choose verify, audit, rebuild or seal')
if __name__=='__main__':main()
