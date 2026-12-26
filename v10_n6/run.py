"""Default operation is a read-only verification. Replays write a new directory."""
from pathlib import Path
import argparse,os,sys,subprocess,uuid,json,importlib.metadata as meta
if not __debug__:raise RuntimeError('Verification requires Python assertions')
sys.dont_write_bytecode=True
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from core6 import *
from checks6 import checkseal,checks
stages=['audit6','explain6','tail6','evaluate6','uncertainty6','roster6','des_run6','physics6','shadow6','diagnose6','addon6','bounds6','validation6','probe6']
def manifest(path,d):
 # The older record and failed partial joins are kept only as provenance.
 files=[*W.glob('*.py'),*W.glob('*.md'),W/'.gitignore',*S.glob('*'),*d.iterdir(),N/'draws.csv',R/'v101_102l/templates.csv',R/'v10_n4/passbands4.py',R/'v10_n/physical.py',D/'history5.py',D/'recovery5.py']
 files.extend((R/'v101_102l/sources').glob('*.gz'))
 files.extend((R/'v10_nppp/sources').rglob('*.csv.gz'))
 paths={v.relative_to(R).as_posix():sha(v) for v in sorted(set(files)) if v.is_file() and v!=path}
 t=dict(files=paths,python=sys.version,packages={name:meta.version(name) for name in ['numpy','pandas','scipy','scikit-learn','astropy','joblib','requests','extinction']},stages=stages,decision='retain H, V11 closed',unusable=['des_scores.csv','i_features.csv'],substitutes=['matched_des_scores.csv','matched_i_features.csv'])
 with path.open('x') as f:json.dump(t,f,indent=2)
 print('saved',path,len(paths),flush=True)
def verify(p):
 t=json.loads(p.read_text())
 for key,h in t['files'].items():assert sha(R/key)==h,key
 print('verified record',len(t['files']),flush=True)
def main():
 mode=argparse.ArgumentParser()
 mode.add_argument('action',choices=['record','verify','replay'],default='verify',nargs='?')
 action=mode.parse_args().action
 assert O==W/'results'
 rec=W/'record.json'
 if action=='record':
  if rec.exists():raise FileExistsError(rec)
  checkseal();checks();manifest(rec,O)
 elif action=='verify':
  verify(rec);checkseal();checks()
 else:
  verify(rec);checkseal()
  dest=W/'replays'/uuid.uuid4().hex;dest.mkdir(parents=True,exist_ok=False)
  print('replaying in',dest,flush=True)
  with (dest/'baseline.json').open('xb') as fp:fp.write((O/'baseline.json').read_bytes())
  env=dict(os.environ,N6_OUTPUT=str(dest))
  for step in stages+['checks6']:
   subprocess.run([sys.executable,'-B',str(W/(step+'.py'))],cwd=W,check=True,env=env)
  for name in ['case_review.csv','comparison.csv','qualification_gates.csv','gri_comparison.csv','shadow_summary.csv','held_alerts.csv']:
   pd.testing.assert_frame_equal(pd.read_csv(dest/name),pd.read_csv(O/name),rtol=1.e-6,atol=1.e-8)
  manifest(dest/'record.json',dest)
if __name__=='__main__':main()
