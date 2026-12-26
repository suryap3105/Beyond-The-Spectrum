"""Offline rebuilding, hashing and validation. Use trusted local checkpoints only."""
from pathlib import Path
import argparse,sys,subprocess,hashlib,json,tempfile,os,csv
P=Path(__file__).resolve().parent;R=P/'results'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inventory():
    files=[*P.glob("*.py"),*P.glob("*.md"),P/'design.json',*(P/'sources').rglob('*'),*R.rglob('*')]
    return {p.relative_to(P).as_posix():digest(p) for p in sorted(files) if p.is_file()}
def verifylocks():
    for k in ['plan','forecast_seal']:
        files=json.loads((R/(k+'.json')).read_text())['sha256']
        for name,value in files.items():
            if digest(P.parent/name)!=value:raise ValueError("Locked file changed "+name)
    def rows(name):
        with (R/(name+".csv")).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
    for k,n in {"roster":5193,"missing_dates":658,"control_screen":133,"conflicts":136,"paired":20,
              "effects":60,"refits":125,"refit_summary":30,"operating_points":335,"replay":65,
              "research/replay":8,"chronological":12,"chronology_refit":18,"chronology_roles":30,"common_history":213}.items():
        found=len(rows(k))
        if found!=n:raise ValueError(f"Unexpected {k} rows {found} vs {n}")
    for k in ["history","later","stresses","common_support","subtypes","ranking_limits","timing","sampling_frame","overlap","requests","availability","weights","source_balance"]:
        if not rows(k):raise ValueError(k)
    assert all(v["n"]==v["matched"] for v in rows("research/replay"))
    assert all(float(v["maximum"])<=1e-9 for v in rows("replay"))
    state=json.loads((R/"readiness.json").read_text())
    assert not state['open_V11'] and state['new_independent_Ibc']==0
    print("Verified role counts, replay and both immutable input ledgers.",flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument("mode",choices=["rebuild","seal","verify","audit"])
    mode=a.parse_args().mode
    env=os.environ.copy()
    env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
          OMP_NUM_THREADS='1',NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    def stage(x):
        subprocess.run([sys.executable,"-B","-u",*x.split()],cwd=P,env=env,check=True)
    manifest=P/'reproduction.json'
    stage('../v105/run.py verify')
    if mode=='rebuild':
        if (R.exists() and any(R.iterdir())) or manifest.exists():raise ValueError('Rebuild in an empty release copy with frozen sources')
        for cmd in ['prepare.py','audit_sources.py','measure.py','train.py','assess.py','stress.py','chronology.py',
                    'reference.py','research.py --build','later.py','verify.py','report.py']:stage(cmd)
    elif mode in ['audit','seal']:stage('verify.py')
    verifylocks()
    inv=inventory()
    if mode in ('seal','rebuild'):
        if manifest.exists():raise FileExistsError('Release exists')
        for k in ['README.md','REVIEW.md','ROADMAP.md']:
            if k not in inv:raise ValueError(k)
        manifest.write_text(json.dumps(dict(python=sys.version,sha256=inv),indent=2),encoding='utf-8')
    if json.loads(manifest.read_text())['sha256']!=inv:raise ValueError('Release digest mismatch')
    print("Verified corrected release",len(inv),"files.",flush=True)
if __name__=='__main__':main()
