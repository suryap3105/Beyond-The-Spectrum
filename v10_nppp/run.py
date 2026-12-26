"""Offline branch runner. Acquire public snapshots separately if moving the workspace."""
from pathlib import Path
import sys,os,hashlib,json,subprocess,importlib.metadata
root=Path(__file__).resolve().parent
stages=['measure','deficit','paired','replay_extra','forecast','transfer','recover','trajectory','blind','secondary','diagnostics','check']
def call(name):
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 subprocess.run([sys.executable,'-B','-u',name+'.py'],check=True,cwd=root,env=env)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def snapshot():
 paths=[*root.glob('*.py'),root/'design.md',root/'freeze.json',root/'README.md']
 paths+=[p for folder in ['sources','results'] for p in (root/folder).rglob('*') if p.is_file() and 'work' not in p.parts and p.suffix!='.joblib']
 return {p.relative_to(root).as_posix():digest(p) for p in sorted(paths)}
if __name__=='__main__':
 option=sys.argv[1] if len(sys.argv)>1 else 'verify'
 file=root/'record.json'
 if option=='record':
  versions={k:importlib.metadata.version(k) for k in ['pandas','numpy','scipy','scikit-learn','joblib','astropy','requests']}
  with file.open('x') as f:json.dump(dict(python=sys.version,versions=versions,files=snapshot()),f,indent=2)
 elif option=='verify':
  expected=json.loads(file.read_text())['files']
  for path,h in expected.items():assert digest(root/path)==h,path
  print(len(expected),'local SHA-256 checks passed',flush=True)
  call('check')
 elif option=='rebuild':
  expected=json.loads(file.read_text())['files']
  for path,h in expected.items():
   if not path.startswith('results/'):assert digest(root/path)==h,path
  for name in stages:call(name)
 else:raise ValueError('use verify or rebuild')
