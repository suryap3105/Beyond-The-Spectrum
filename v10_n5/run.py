"""Run offline on the complete local archive. No archive access in verify or rebuild."""
import sys,os,subprocess,platform,hashlib,json
from pathlib import Path
from importlib.metadata import version
W=Path(__file__).resolve().parent
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
def call(s):
 subprocess.run([sys.executable,'-B','-u',*s.split()],cwd=W,check=True)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def release():
 upstream=[W.parent/k for k in ['v10/inputs/yse_dr1_zenodo.tar.gz','v10_n/results/bank.npz','v10_n/results/matched.csv','v10_n/results/yse_screen.csv','v10_n4/results/outcomes.csv','v10_nplus/results/spectra.csv','v10_n4/lib4.py','v10_n4/passbands4.py','v10_n4/axes4.py','v10_n/physical.py','v101_102l/templates.csv','paper_diagnostics/graph_study/common.py','v10_n4/results/nuisance.csv']]
 upstream+=list((W.parent/'v10_nppp/sources').rglob('*.csv.gz'))+list((W.parent/'v101_102l/sources').glob('*.gz'))
 upstream+=list((W.parent/'v102s/results/rotations').glob('rot*.npz'))
 for k in range(5):
  upstream.extend([W.parent/f'v104c/results/forecasts/fold{k:02}.npz',W.parent/f'v104c/results/models/fit{k:02}.joblib'])
 files=[p for p in W.rglob('*') if p.is_file() and p.name!='record.json' and '__pycache__' not in p.parts]+upstream
 hashes={p.relative_to(W.parent).as_posix():digest(p) for p in sorted(files)}
 return dict(python=sys.version,system=platform.platform(),libraries={k:version(k) for k in ['scipy','pandas','numpy','scikit-learn','astropy','joblib','extinction','requests']},files=hashes)
def main():
 key=sys.argv[1] if len(sys.argv)>1 else 'verify'
 assert key in ['verify','record','rebuild'] and sys.flags.optimize==0
 path=W/'record.json'
 if key=='rebuild':
  # Run scripts separately to isolate older import paths. Input roles stay immutable.
  for task in ['base5.py','cohort5.py','phase5.py','validate_bands5.py','grid5.py','posterior5.py','anchor5.py','history5.py','checkpoint5.py','recovery5.py','eval5.py','shadow5.py','gates5.py','audit5.py']:call(task)
 from checks5 import verify
 verify()
 current=release()
 if key=='record':
  with path.open('x') as f:json.dump(current,f,indent=2)
 else:
  previous=json.loads(path.read_text())
  dif=[k for k,v in previous['files'].items() if current['files'].get(k)!=v]
  assert not dif,dif
  if previous['libraries']!=current['libraries']:print('Dependency versions differ from the original record')
 print('Verified',len(current['files']),'file hashes. Research only. V11 closed.')
if __name__=='__main__':main()
