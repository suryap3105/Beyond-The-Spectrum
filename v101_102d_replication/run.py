"""Offline entry point for V10.1D and V10.2D replication. Run from the local project."""
from pathlib import Path
import os,sys,hashlib,json,subprocess,tempfile,platform
from importlib.metadata import version
P=Path(__file__).resolve().parent;ROOT=P.parent;MANIFEST=P/'reproduction.json'
STEPS=['archive_d.py index exposures','enroll_d.py','phot_d.py','eso_d.py','frames_d.py','spectra_d.py','products_d.py',
       'gcn_d.py','prior_d.py','aliases_d.py','streams_d.py','times_d.py','forecast_d.py','packet_d.py','gcn_d.py all',
       'outcomes_d.py','verify_d.py','analysis_d.py','release_d.py','diagnosis_d.py','queue_d.py','audit_d.py']
def call(name):
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    subprocess.run([sys.executable,'-B','-u',str(P/name.split()[0]),*name.split()[1:]],check=True,cwd=ROOT,env=env)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def files():
    study=[p for p in P.rglob('*') if p.is_file() and p!=MANIFEST and '__pycache__' not in p.parts]
    parents=[ROOT/'v101_102c/reproduction.json']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(study+parents)}
def verify():
    record=json.loads(MANIFEST.read_text())['sha256']
    current=files()
    for k in set(current)|set(record):
        if current.get(k)!=record.get(k):raise ValueError('Study file changed '+k)
    print('Verified',len(record),'digests for V10.1D and V10.2D replication',flush=True)
    call('../v101_102c/run.py')
def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if mode in ['verify','audit']:
        verify()
        if mode=='audit':call('audit_d.py')
    elif mode=='rebuild':
        if MANIFEST.exists() or (P/'results').exists():raise FileExistsError('Rebuild in a new working copy')
        call('../v101_102c/run.py')
        for name in STEPS:call(name)
    elif mode=='seal':
        if MANIFEST.exists():raise FileExistsError('Study already sealed')
        call('audit_d.py')
        record=dict(python=platform.python_version(),packages={k:version(k) for k in ['numpy','scipy','pandas','astropy','joblib','numba','lightgbm','scikit-learn','requests','unlzw3']},sha256=files())
        with MANIFEST.open('x') as fp:json.dump(record,fp,indent=2)
        verify()
    else:raise ValueError(mode)
if __name__=='__main__':main()
