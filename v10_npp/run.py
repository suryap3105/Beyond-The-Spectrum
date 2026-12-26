"""Rebuild offline from cached, screened inputs, leaving upstream evidence untouched."""
import sys,os,subprocess,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
def main():
 if (D/'snapshot.json').exists():
  for file,digest in json.loads((D/'snapshot.json').read_text()).items():
   with (D.parent/file).open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,'Snapshot changed '+file
 for script in ['taxonomy','build','model','policy','audit_pp','validate','interventions','supplement','pace','checks']:
  print('Running',script,flush=True)
  subprocess.run([sys.executable,'-B','-u',str(D/(script+'.py'))],check=True,cwd=D)
if __name__=='__main__':main()
