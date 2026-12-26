"""Offline, reproducible within the existing sCT-RDT workspace."""
import os,sys,runpy
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
steps=['replay','score','assess_plus','audit','environment','matched','diagnostics','check']
for s in steps:
 print('Starting',s,flush=True)
 runpy.run_path(str(D/(s+'.py')),run_name='__main__')
