"""Verify or regenerate V10.1I and V10.2I from the cached public survey data."""
from pathlib import Path
import os,sys,json,ast,subprocess,re,tempfile,hashlib
D=Path(__file__).resolve().parent
R=D.parent;MANIFEST=D/'checksums.json'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def snapshot():
    paths=['v104g_graph/checksums.json','v101_102e/base_e.py','v101_102d_replication/common_d.py','v101_102a/fetch_a.py',
           'v101_102a/visits_a.py','v101_102b/screen_b.py','v101s/linkage.py','v10/inputs/identity_records.csv.gz',
           'v101_102e/sources/sn2026.gz','v101_102e/sources/log2026.gz','v101_102e/sources/bts2026.gz',
           'v101_102e/results/exclusions.csv.gz','v101_102d_replication/results/exclusions.csv.gz',
           'v101_102c/results/exclusions.csv.gz','v101_102b/results/screen_exclusions.csv.gz','v101_102a/results/screen_exclusions.csv']
    paths+=['v101_102h/'+f for f in ['checksums.json','base_h.py','timing_h.py','acquire_h.py','supplement.csv','supplement.npz','timing.npz','exclusions.csv.gz']]
    paths+=['v102s/results/base.npz','v102s/results/curves.joblib','v101_102c/results/streams.joblib','v101_102c/results/timed_events.csv','v101_102c/results/schedules.csv','v101s/results/joint_parents.csv','v101_102e/results/repair_oof.npz']
    paths+=[f'v101_102c/sources/catalogues/SN{y}.gz' for y in range(2018,2023)]
    paths+=[f'v101_102e/sources/sn{y}.gz' for y in range(2023,2026)]
    paths+=[f'v102s/results/rotations/rot{k:02}.npz' for k in range(5)]
    paths+=[f'v104c/results/forecasts/fold{k:02}.npz' for k in range(5)]
    shared={f:digest(R/f) for f in paths}
    study={p.relative_to(D).as_posix():digest(p) for p in sorted(D.rglob('*')) if p.is_file() and p!=MANIFEST and '__pycache__' not in p.parts}
    return dict(upstream=shared,study=study)
def main():
    if not __debug__:raise SystemExit('Validation requires assertions')
    if len(sys.argv)!=2 or sys.argv[1] not in ('run','seal','verify'):raise SystemExit('Use verify, run or seal')
    action=sys.argv[1]
    for tag in ['plan']:
        assert digest(D/(tag+'.json'))==(D/(tag+'.sha256')).read_text().strip()
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.setdefault('NUMBA_CACHE_DIR',str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    def launch(path,*args):
        subprocess.run([sys.executable,'-B','-u',str(path),*args],cwd=R,check=True,env=env)
    launch(R/'v101_102h/run.py','verify')
    if action!='seal':
        saved=json.loads(MANIFEST.read_text());now=snapshot()
        assert now['upstream']==saved['upstream']
        if action=='verify':assert now==saved
        else:
            for path,h in saved['study'].items():
                if path.startswith('sources/') or path.endswith(('.py','.json','.sha256')) and path!='status.json':
                    assert now['study'][path]==h,path
    if action=='run':
        for stage in 'fetch screen cones extend admit check backfill old single spectra timing analyze diagnose audit'.split():
            launch(D/(stage+'_i.py'))
    for path in D.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    for path in D.glob('*.md'):
        for name in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            assert name.startswith('https://') or (D/name).is_file(),name
    state=json.loads((D/'status.json').read_text())
    assert not state['deployed'] and state['gates_passed']==0 and state['examined']==76 and state['policies']==38 and state['paired_passed']==0 and state['single_only_training']==3 and state['qualification_cases_added']==0
    snap=snapshot()
    if action in ('run','seal'):MANIFEST.write_text(json.dumps(snap,indent=2)+'\n')
    assert snap==json.loads(MANIFEST.read_text())
    print('Verified',len(snap['study']),'local files and',len(snap['upstream']),'direct upstream hashes.',state['status'])
if __name__=='__main__':main()
