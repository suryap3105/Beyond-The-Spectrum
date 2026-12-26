"""Reproduce V10.3J from the local development inputs and verify all snapshots."""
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
    paths=['v101_102j/'+name for name in ['checksums.json','base_j.py','views.joblib','frozen.npz','pred.npz','grid.csv','redshift.csv','visits.csv','colors.csv','color_j.py','model_j.py','analyze_j.py','arnett_j.py','acquire_j.py','exclusions.csv.gz','secondary_exclusions.csv.gz','literature_exclusions.csv.gz']]
    paths+=['v102s/results/hosts.csv','v102c/results/features.npz','v101_102i_validation/alias_holds.csv','v10/inputs/identity_records.csv.gz','v101_102a/features_a.py','v101_102c/results/streams.joblib','v101_102e/results/repair_oof.npz','v101s/results/joint_parents.csv','v104f_graph/inference_f.py','v104f_graph/base_f.py']
    for k in range(5):paths.extend([f'v104c/results/models/fit{k:02}.joblib',f'v104c/results/forecasts/fold{k:02}.npz',f'v102s/results/rotations/rot{k:02}.npz'])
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
    launch(R/'v101_102j/run.py','verify')
    if action!='seal':
        saved=json.loads(MANIFEST.read_text());now=snapshot()
        assert now['upstream']==saved['upstream']
        if action=='verify':assert now==saved
        else:
            for path,h in saved['study'].items():
                if path.startswith('sources/') or path.endswith(('.py','.json','.sha256')) and path!='status.json':
                    assert now['study'][path]==h,path
    if action=='run':
        for stage in 'ps1 measure host train backbone special analyze recover guard stability selection bags weight audit'.split():
            launch(D/(stage+'_k.py'))
    for path in D.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    for path in D.glob('*.md'):
        for name in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            assert name.startswith('https://') or (D/name).is_file(),name
    state=json.loads((D/'status.json').read_text())
    assert not state['deployed'] and not state['qualification_evaluated'] and state['qualification_cases_added']==0
    assert state['main_evaluations']==560 and state['gate_passes']==0
    assert state['advances']==0 and not state['policy_changed'] and state['core_replication']
    assert state['sparse']==1493 and state['sparse_Ibc']==83 and state['training_checks']==140
    snap=snapshot()
    if action in ('run','seal'):MANIFEST.write_text(json.dumps(snap,indent=2)+'\n')
    assert snap==json.loads(MANIFEST.read_text())
    print('Verified',len(snap['study']),'local files and',len(snap['upstream']),'direct upstream hashes.',state['status'])
if __name__=='__main__':main()
