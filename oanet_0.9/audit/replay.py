"""Verify the private bundle, or reproduce local analysis in scratch space."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def run(job,*args):
    print('Checking',*args,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=job,check=True,
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(job/'.mpl')))

def main():
    if not __debug__: raise RuntimeError('Checks require Python assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--rebuild',action='store_true',help='Recreate the primary fit, explanations and case tables from locked local detections')
    p.add_argument('--extension',action='store_true',help='Also regenerate the matched models and diagnostics')
    p.add_argument('--spectra',action='store_true',help='Recompute optical comparisons, infrared and SAGE with local banks')
    args=p.parse_args()
    manifest=ROOT/'SHA256SUMS.txt'
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            h,file=line.split('  ',1)
            assert (ROOT/file).resolve().is_relative_to(ROOT)
            assert digest(ROOT/file)==h,file
    for name in ['tests/test_methods.py','tests/test_audit.py','spectral/verify.py','audit/verify.py']:
        run(ROOT,name)
    with tempfile.TemporaryDirectory() as t:
        job=Path(t)
        def copy(name):
            dest=job/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/name,dest)
        def compare(files):
            for f in files:
                if digest(job/f)!=digest(ROOT/f): raise RuntimeError('Different output: '+str(f))
        for folder,pattern in [('results','*.csv'),('.','*.py'),('audit','*.py'),('audit','*.tpl'),('spectral','*.py'),('spectral','*.csv'),('spectral','*.tpl')]:
            for file in (ROOT/folder).glob(pattern):copy(file.relative_to(ROOT))
        run(job,'check.py')
        compare(['output/checks.json'])
        if not (args.rebuild or args.extension or args.spectra):
            print('PASS  arithmetic, evidence and explanation checks')
            return
        for path in ('tmp','output/revision','output/explain','data'):
            (job/path).mkdir(exist_ok=True,parents=True)
        for f in ('all_cases.csv','case_records.csv'):copy('output/'+f)
        if args.spectra:
            for name in ('observed','sage_templates','sagepkgs'):
                shutil.copytree(ROOT/'tmp'/name,job/'tmp'/name)
            for f,h in [('templates.zip','5d4f88a7acda44c71d2adef3310588fa7d833e3c1884d6119dbfe236bb099950'),
                        ('templates-v1.2.5.zip','c78302e2771c28e87e0f8c71d6d149f11ac30c3805cd81d081d0a7765757dd03')]:
                copy('tmp/'+f)
                assert digest(job/'tmp'/f)==h
            for command in ['compare','nir','register','sage','sage --alternate','atlas']:
                run(job,'-m',*('spectral.'+command).split())
            compare([f.relative_to(job) for f in (job/'output/revision').glob('*.csv')])
        if args.rebuild or args.extension:
            det='data/detections.parquet'
            copy(det)
            assert digest(job/det)=='99d9396e470a545a01bd237bb898051288eab52276e2372571265df36a1c5759'
            for file in (ROOT/'output/revision').glob('*.csv'): copy(file.relative_to(ROOT))
            for step in ['fits','features','models','evaluate','transfer','sensitivity']:
                run(job,step+'.py')
            compare(['results/'+f+'.csv' for f in ('fits_base','fits_thin','predictions','decisions','metrics',
                'intervals','adapted_predictions','label_sensitivity','subtypes','calibration','stress','standardized')])
            if args.extension:
                for step in ['observing','paired','diagnostics']:run(job,'-m','spectral.'+step)
                compare([f.relative_to(job) for f in (job/'output/revision').glob('*.csv')])
            for step in ['paths','quantum','cases','review']:run(job,'-m','audit.'+step)
            compare([f.relative_to(ROOT) for f in (ROOT/'output/explain').glob('*.csv')])
            compare(['output/explain/index.html'])
    print('PASS  requested local replay')
if __name__=='__main__':main()
