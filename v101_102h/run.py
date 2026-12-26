"""Verify or regenerate V10.1H and V10.2H from the cached public survey data."""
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
    shared={f:digest(R/f) for f in paths}
    study={p.relative_to(D).as_posix():digest(p) for p in sorted(D.rglob('*')) if p.is_file() and p!=MANIFEST and '__pycache__' not in p.parts}
    return dict(upstream=shared,study=study)
def main():
    if not __debug__:raise SystemExit('Validation requires assertions')
    if len(sys.argv)!=2 or sys.argv[1] not in ('run','seal','verify'):raise SystemExit('Use verify, run or seal')
    action=sys.argv[1]
    for tag in ['plan','extension']:
        assert digest(D/(tag+'.json'))==(D/(tag+'.sha256')).read_text().strip()
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.setdefault('NUMBA_CACHE_DIR',str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    def launch(path,*args):
        subprocess.run([sys.executable,'-B','-u',str(path),*args],cwd=R,check=True,env=env)
    launch(R/'v104g_graph/run.py','verify')
    if action!='seal':
        saved=json.loads(MANIFEST.read_text());now=snapshot()
        assert now['upstream']==saved['upstream']
        if action=='verify':assert now==saved
        else:
            for path,h in saved['study'].items():
                if path.startswith('sources/') or path.endswith(('.py','.json','.sha256')) and path!='status.json':
                    assert now['study'][path]==h,path
    if action=='run':
        for stage in 'acquire reasons september palomar broad optical timing analyze shapes transfer factors audit'.split():
            launch(D/(stage+'_h.py'))
    for path in D.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    for path in D.glob('*.md'):
        for name in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            assert name.startswith('https://') or (D/name).is_file(),name
    state=json.loads((D/'status.json').read_text())
    assert not state['deployed'] and state['gates_passed']==0 and state['examined']==138 and state['qualification_cases_added']==0
    snap=snapshot()
    if action in ('run','seal'):MANIFEST.write_text(json.dumps(snap,indent=2)+'\n')
    assert snap==json.loads(MANIFEST.read_text())
    print('Verified',len(snap['study']),'local files and',len(snap['upstream']),'direct upstream hashes.',state['status'])
if __name__=='__main__':main()
