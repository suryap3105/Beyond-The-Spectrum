"""One-command clean replay without overwriting the research results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent
STAGES=('cohorts','fits','features','models','evaluate','transfer','labels','sensitivity')
TABLES=('parents','counts','flow','fits_base','fits_thin','sources','predictions','metrics','intervals',
        'stress','period','standardized','calibration','decisions','influence','subtypes','adaptation','adapted',
        'adapted_predictions','adapted_ci','records','targeted_audit','evidence','labels','alternatives',
        'flip_stress','label_sensitivity','month_clusters','cells_ATLAS','cells_ZTF','cells_Transfer')

def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-pdf',action='store_true')
    parser.add_argument('--from-detections',action='store_true',
                        help='Replay the models from the compact local review archive.')
    args=parser.parse_args()
    (ROOT/'tmp').mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',SOURCE_DATE_EPOCH='1797724800')
    start=datetime.now(timezone.utc)
    with TemporaryDirectory(dir=ROOT/'tmp',prefix='replay_') as folder:
        job=Path(folder)/'study'
        for name in ['data','results','tests','paper','output']:
            (job/name).mkdir(parents=True)
        for file in [*ROOT.glob('*.py'),*ROOT.glob('tests/*.py'),*ROOT.glob('data/*.jsonl'),
                     *ROOT.glob('data/*.csv'),*ROOT.glob('paper/*.tex'),*ROOT.glob('paper/*.cls')]:
            shutil.copyfile(file,job/file.relative_to(ROOT))
        env.setdefault('OANET09_INPUT_ROOT',str(ROOT.parent))
        env['MPLCONFIGDIR']=str(job/'.mpl')
        imported=set()
        if args.from_detections:
            imported={'parents','flow','counts','sources','evidence','labels','records','targeted_audit'}
            reference=json.loads((ROOT/'output/replay.json').read_text(encoding='utf8'))['byte_matches']
            for file in imported:
                name=f'results/{file}.csv'
                if digest(ROOT/name)!=reference[name]:
                    raise RuntimeError('Input differs from archive replay: '+name)
                shutil.copyfile(ROOT/name,job/name)
            detections=ROOT/'data/detections.parquet'
            if digest(detections)!='99d9396e470a545a01bd237bb898051288eab52276e2372571265df36a1c5759':
                raise RuntimeError('Incorrect detection table')
            shutil.copyfile(detections,job/'data/detections.parquet')
        def execute(stage):
            print('Running',stage,flush=True)
            subprocess.run([sys.executable,'-B','-X','utf8',stage+'.py'],cwd=job,env=env,check=True)
        execute('tests/test_methods')
        for stage in STAGES:
            if args.from_detections and stage in ('cohorts','labels'):
                continue
            execute(stage)
        paths=['results/'+file+'.csv' for file in TABLES if file not in imported]
        execute('check')
        execute('figures')
        paths.append('output/checks.json')
        paths.extend('paper/'+f.name for f in sorted((job/'paper').glob('*.pdf')))
        hashes={}
        for name in paths:
            hashes[name]=digest(job/name)
            if hashes[name]!=digest(ROOT/name):
                raise RuntimeError(f'Replay differs at {name}')
        if not args.no_pdf:
            execute('typeset')
            for name in ('paper/ablations.tex','paper/seasons.tex'):
                hashes[name]=digest(job/name)
                if hashes[name]!=digest(ROOT/name):
                    raise RuntimeError(f'Replay differs at {name}')
        out=dict(start=start.isoformat(),end=datetime.now(timezone.utc).isoformat(),
                 python=sys.version,compiled_manuscript=not args.no_pdf,byte_matches=hashes)
        receipt=ROOT/'output'/('detection_replay.json' if args.from_detections else 'replay.json')
        receipt.write_text(json.dumps(out,indent=2),encoding='utf8')
        print(f'Byte-identical files: {len(hashes)}')
if __name__=='__main__':
    run()
