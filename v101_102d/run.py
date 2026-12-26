"""Read-only offline integrity and numeric checks, plus regeneration in a clean local study copy."""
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
    for base in ['v10','v101','v102','v103','v104','v105','v101_102r','scripts']:
        files.extend((ROOT/base).glob('*.py'))
    files.extend(ROOT/item for item in ['v10/inputs/labels.csv','v10/benchmark/controls.csv.gz','v10/results/forecast.csv','v10/inputs/future.csv.gz','v10/inputs/visits.joblib','v101/results/parents.csv',
        'v101/results/measurements.npz','v101_102r/results/roster.csv','v101_102r/results/day90.npz','v101_102r/results/curves.joblib',
        'v101_102r/reproduction.json','v101_102r/design.json','v102/design.json','v103/design.json','v104/design.json','v105/design.json'])
    files=[p for p in files if p.is_file()]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}
def verify():
    hist=json.loads(M.read_text())['sha256']
    for name,val in hist.items():
        path=ROOT/name
        if not path.is_file() or sha(path)!=val:raise ValueError('Changed or missing file '+name)
    for rec in ['plan','forecast_seal']:
        d=json.loads((P/'results'/(rec+'.json')).read_text())['sha256']
        for name,val in d.items():
            if hist.get(name)!=val:raise ValueError('Input or prediction has changed '+name)
    print("Verified",len(hist),"local digests and both study seals")
def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if mode in ['verify','audit']:
        verify()
        if mode=='audit':run('verify.py')
    elif mode=='seal':
        if M.exists():raise FileExistsError('Already sealed')
        record=dict(python=platform.python_version(),packages={k:version(k) for k in ['numpy','scipy','pandas','astropy','joblib','numba','lightgbm','scikit-learn']},sha256=inventory())
        with M.open('x') as f:json.dump(record,f,indent=2)
        verify()
    elif mode=='rebuild':
        if M.exists() or (P/'results').exists():raise FileExistsError('Rebuild only in a separate clean study copy')
        for name in ['hosts','cadence','blocks','recover','fit','evaluate_d','diagnostics','distances_d','verify']:run(name+'.py')
    else:raise ValueError('Choose verify, audit, rebuild or seal')
if __name__=='__main__':main()
