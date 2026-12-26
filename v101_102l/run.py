"""Reproduce V10.1L and V10.2L from the local development inputs and verify all snapshots."""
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
    paths=['v103j/'+name for name in ('checksums.json','run.py','plan.json','plan.sha256','features.csv','pred.npz','base_k.py','source_k.py','measure_k.py')]
    paths+=['v104f_graph/cut_inputs.npz','v101_102i/analyze_i.py','v101_102i_validation/base_v.py','v104c/ROADMAP.md']
    paths+=['v101_102j/'+name for name in ['checksums.json','base_j.py','views.joblib','frozen.npz','pred.npz','grid.csv','redshift.csv','visits.csv','colors.csv','color_j.py','model_j.py','analyze_j.py','arnett_j.py','acquire_j.py','exclusions.csv.gz','secondary_exclusions.csv.gz','literature_exclusions.csv.gz']]
    paths+=['v102s/results/hosts.csv','v102c/results/features.npz','v101_102i_validation/alias_holds.csv','v10/inputs/identity_records.csv.gz','v101_102a/features_a.py','v101_102c/results/streams.joblib','v101_102e/results/repair_oof.npz','v101s/results/joint_parents.csv','v104f_graph/inference_f.py','v104f_graph/base_f.py']
    for k in range(5):paths.extend([f'v104c/results/models/fit{k:02}.joblib',f'v104c/results/forecasts/fold{k:02}.npz',f'v102s/results/rotations/rot{k:02}.npz'])
    paths+=['v104j/'+k for k in ['checksums.json','run.py','shifts.csv','pred.npz','policy_l.py','learn_l.py','base_l.py']]
    paths+=['v101_102i/sources/tree_sne-'+s+'.'+t for s in ('2010-2014','2015-2019') for t in ('json','gz')]
    paths+=['v101_102h/timing_h.py','v101_102h/base_h.py','v101_102c/results/timed_events.csv','v101_102c/results/schedules.csv','v103j/train_k.py','v103j/hosts.csv','v101_102i_validation/exclusions.csv.gz','v101_102i/exclusions.csv.gz','v101_102h/exclusions.csv.gz','v101_102e/results/exclusions.csv.gz']
    paths+=['v101_102k/'+name for name in ['checksums.json','run.py','base_m.py','math_m.py','audit_m.py','follow.npz','budget.npz','refined.npz','visits.csv','histories.joblib','fetch_m.py']]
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
    launch(R/'v101_102k/run.py','verify')
    if action!='seal':
        saved=json.loads(MANIFEST.read_text());now=snapshot()
        assert now['upstream']==saved['upstream']
        if action=='verify':assert now==saved
        else:
            for path,h in saved['study'].items():
                if path.startswith('sources/') or path.endswith(('.py','.json','.sha256')) and path!='status.json':
                    assert now['study'][path]==h,path
    if action=='run':
        for stage in 'grid bank post augment primary timing classify fallback secondary calibrate design analyze utility audit'.split():
            launch(D/(stage+'_n.py'))
    for path in D.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    for path in D.glob('*.md'):
        for name in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            assert name.startswith('https://') or (D/name).is_file(),name
    state=json.loads((D/'status.json').read_text())
    assert not state['deployed'] and not state['qualification_evaluated'] and state['qualification_cases_added']==0
    assert state['models_and_schedules']==136 and state['gate_passes']==0
    assert state['all_score_checks']==272 and not state['policy_changed']
    assert state['sparse']==1493 and state['sparse_Ibc']==83 and state['synthetic_evaluation_subjects']==0
    snap=snapshot()
    if action=='seal':MANIFEST.write_text(json.dumps(snap,indent=2)+'\n')
    stored=json.loads(MANIFEST.read_text())
    if snap!=stored:
        for region in ('study','upstream'):
            changed=[name for name in set(snap[region])|set(stored[region]) if stored[region].get(name)!=snap[region].get(name)]
            if changed:print(region,'changed',sorted(changed))
        raise AssertionError('Snapshot mismatch')
    print('Verified',len(snap['study']),'local files and',len(snap['upstream']),'direct upstream hashes.',state['status'])
if __name__=='__main__':main()
