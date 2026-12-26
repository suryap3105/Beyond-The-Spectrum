"""Replay in an empty directory. The optional raw branch requires local third-party banks."""
import os,sys,datetime,subprocess,shutil,json,traceback
from pathlib import Path as P
from repair.freeze import sha

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def copy(job,p):
    f=job/p
    f.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(p,f)
def stage(job,raw):
    job.mkdir(parents=True,exist_ok=False)
    original=json.loads(P('verification/v2/inputs.json').read_text())['files']
    for name,checksum in original.items():
        if name.startswith('tmp/') and not raw or name.endswith(('.zip','.bundle')) and name.startswith('output/'):continue
        assert sha(name)==checksum,name
        copy(job,name)
    for path in [*P('repair').glob('*.*'),P('verification/v2/inputs.json')]:
        copy(job,path)
    if raw:
        for name in ['tmp/sagepkgs','tmp/repair_deps']:
            shutil.copytree(name,job/name,ignore=shutil.ignore_patterns('__pycache__'))
        for path in P('tmp/repair_sources').iterdir():
            if path.is_file() and (path.name in ['62213.dat','62270.dat','bank.zip'] or path.name in json.loads(P('audit/spectral_reconciliation/external_hashes.json').read_text())):copy(job,path)
        for path,h in json.loads(P('audit/spectral_reconciliation/external_hashes.json').read_text()).items():
            assert sha(job/'tmp/repair_sources'/path)==h
    else:
        # Portable study starts at the numerical spectra derivatives.
        for name in ['spectral_file_manifest.csv','supplement.csv','ngsf.csv','primary.csv','alternate.csv','template_checks.csv','sage_references.csv','ngsf_config.json']:
            copy(job,P('audit/spectral_reconciliation')/name)
    (job/'tmp').mkdir(exist_ok=True)
    (job/'verification/v2/logs').mkdir(parents=True,exist_ok=True)

def run(job,name,command):
    root=job/'verification/v2/logs'
    rec=dict(id=name,started=now(),command=command,code={p.name:sha(p) for p in sorted((job/'repair').glob('*.py'))},
        configuration=sha(job/'repair/protocol.md'),inputs=sha(job/'verification/v2/inputs.json'))
    print('Start',name,rec['started'],flush=True)
    with (root/(name+'.txt')).open('x') as log:
        proc=subprocess.run([sys.executable,'-B','-u','-X','utf8','-m','repair.'+command[0],*command[1:]],
            cwd=job,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     MPLCONFIGDIR=str((job/'tmp/mpl').resolve())))
    rec.update(finished=now(),status=proc.returncode,log=sha(log.name))
    (root/(name+'.json')).write_text(json.dumps(rec,indent=2))
    if proc.returncode:raise RuntimeError(P(log.name).read_text(encoding='utf8')[-1500:])
    print('End',name,rec['finished'],flush=True)
if __name__=='__main__':
    job=P(sys.argv[1]).resolve()
    if 'stage' in sys.argv:stage(job,'raw' in sys.argv)
    steps=dict(custom=['spectra','custom'],ngsf=['ngsf'],sage=['spectra','sage'],evidence=['evidence'],
               teachers=['teachers'],quantum=['quantum'],baseline=['baseline'],views=['baseline','views'],
               classifier=['classify'],statistics=['statistics'],explorer=['explorer'],refit=['refit'],
               dossiers=['dossiers'],diagnostics=['diagnostics'])
    for name in sys.argv[2:]:
        if name in steps:run(job,name,steps[name])
        elif name not in ['raw','stage']:raise ValueError(name)
