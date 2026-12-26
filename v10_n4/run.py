"""Run in the project environment. Network-free replay from local caches."""
from pathlib import Path
import sys,hashlib,os,json,subprocess,importlib.metadata
home=Path(__file__).resolve().parent
sequence='cases4 frame4 rotation4 anchor4 gp4 axes4 match4 shadow4 reveal4 registry4 analysis4 historical4 static4 final4 checks4'.split()
def run(s):
 e=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
 subprocess.run([sys.executable,'-B','-u',s+'.py'],cwd=home,env=e,check=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def snapshot():
 p=[*home.glob('*.py'),*home.glob('*.md'),home/'events.json',home/'prescore.json',home/'reader.json']
 for d in ['results','sources']:p.extend([f for f in (home/d).rglob('*') if f.is_file()])
 return {k.relative_to(home).as_posix():sha(k) for k in sorted(p)}
if __name__=='__main__':
 option=sys.argv[1] if len(sys.argv)>1 else 'verify'
 meta=home/'record.json'
 if option=='record':
  with meta.open('x') as file:json.dump(dict(python=sys.version,packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','joblib','scikit-learn','lightgbm','astropy','extinction']},files=snapshot()),file,indent=2)
 elif option=='verify':
  snap=json.loads(meta.read_text())['files']
  for p,key in snap.items():assert sha(home/p)==key,p
  print('Verified',len(snap),'research files',flush=True);run('checks4')
 elif option=='rebuild':
  for name in sequence:run(name)
 else:raise ValueError('verify or rebuild')
