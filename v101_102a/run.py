"""Offline replay of V10.1A + V10.2A. All paths remain relative to the local project root."""
import sys,hashlib,os,subprocess,json,platform,tempfile
from pathlib import Path
from importlib.metadata import version
P=Path(__file__).resolve().parent;ROOT=P.parent;M=P/'reproduction.json'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(name):
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    subprocess.run([sys.executable,'-B','-u',str(P/name.split()[0]),*name.split()[1:]],check=True,cwd=ROOT,env=env)
def inventory():
    files=[p for p in P.rglob('*') if p.is_file() and p!=M and '__pycache__' not in p.parts]
    for seal in ('data','transfer','fit','forecast','visits','cadence'):
        files.extend(ROOT/name for name in json.loads((P/'results'/(seal+'_seal.json')).read_text())['sha256'])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}
def check():
    record=json.loads(M.read_text())['sha256']
    for name,num in record.items():
        if sha(ROOT/name)!=num:raise ValueError('Changed study file '+name)
    for seal in ('data_seal','transfer_seal','fit_seal','forecast_seal','visits_seal','cadence_seal'):
        for name,digest in json.loads((P/'results'/(seal+'.json')).read_text())['sha256'].items():
            if record.get(name)!=digest:raise ValueError('Changed sealed file '+name)
    print('Verified',len(record),'study digests and all six seals')
    run('../v104c/run.py')
def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if mode in ['verify','audit']:
        check()
        if mode=='audit':run('audit_a.py')
    elif mode=='seal':
        if M.exists():raise FileExistsError('Already sealed')
        run('audit_a.py')
        run('../v104c/run.py')
        record=dict(python=platform.python_version(),packages={k:version(k) for k in ['numpy','scipy','pandas','astropy','joblib','numba','lightgbm','scikit-learn','requests']},sha256=inventory())
        with M.open('x') as f:json.dump(record,f,indent=2)
        check()
    elif mode=='rebuild':
        if M.exists() or (P/'results').exists():raise FileExistsError('Use a separate copy without V10.1A + V10.2A results or manifest')
        run('../v104c/run.py')
        for name in ['fetch_a.py','identify_a.py','lookup_a.py','admit_a.py','visits_a.py initial added','features_a.py','field_a.py','fit_a.py','cadence_a.py','release_a.py','roster_a.py','assess_a.py','diagnose_a.py','cross_a.py','audit_a.py']:run(name)
    else:raise ValueError(mode)
if __name__=='__main__':main()
