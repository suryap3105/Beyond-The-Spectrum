"""Reproduce or verify V10.4G with the existing project environment and historical inputs."""
import ast,hashlib,json,os,re,subprocess,sys,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parent
MANIFEST=D/'checksums.json'
STEPS='base templates edges head score inference influence stress repair robust audit'.split()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def inputs():
    files=['v104f_graph/checksums.json','v101s/results/joint_parents.csv','v101s/results/parents.csv',
        'v101_102e/results/repair_oof.npz','v102s/results/curves.joblib','v102s/results/limits.joblib',
        'v102s/fit_p.py','paper_diagnostics/graph_study/common.py','paper_diagnostics/graph_study/neighbors.py',
        'paper_diagnostics/controls.py','v101_102d_replication/common_d.py']
    files += ['v101_102c/results/'+f for f in ('streams.joblib','replay_inputs.npz','calls.npz','timed_events.csv','schedules.csv')]
    for k in range(5):
        files += [f'v102s/results/rotations/rot{k:02}.npz',f'v104c/results/forecasts/fold{k:02}.npz',f'v104c/results/models/fit{k:02}.joblib']
    return {name:sha(ROOT/name) for name in files}
def local():
    return {p.name:sha(p) for p in sorted(D.iterdir()) if p.is_file() and p!=MANIFEST and p.suffix in ('.py','.md','.json','.npz','.csv','.sha256')}
def run():
    if not __debug__:raise SystemExit('Use the interpreter without optimization to retain validation checks')
    if len(sys.argv)!=2 or sys.argv[1] not in ['seal','run','verify']:raise SystemExit('Choose run, verify or seal')
    mode=sys.argv[1]
    assert sha(D/'design.json')==(D/'design.sha256').read_text().strip()
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env.setdefault('NUMBA_CACHE_DIR',str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    def launch(path,*args):subprocess.run([sys.executable,'-B','-u',str(path),*args],cwd=ROOT,env=env,check=True)
    launch(ROOT/'v104f_graph/run.py','verify')
    src=inputs()
    if mode!='seal':
        saved=json.loads(MANIFEST.read_text())
        assert src==saved['inputs'],'Upstream input drift'
    if mode=='run':
        for key in STEPS:launch(D/(key+'_g.py'))
    for p in D.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    for p in D.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            assert link.startswith('https://') or (D/link).is_file(),link
    state=json.loads((D/'status.json').read_text())
    assert state['passed']==0 and state['all_paired_passed']==0 and state['inputs']=='historical development only'
    assert not state['activated'] and state['score_policy_population_rows']==996 and state['independent_edge_recomputations']==1920
    snap={'inputs':src,'study':local()}
    if mode in ['run','seal']:MANIFEST.write_text(json.dumps(snap,indent=2)+'\n',encoding='utf-8')
    assert snap==json.loads(MANIFEST.read_text())
    print('Verified V10.4G files',len(snap['study']),'upstream fingerprints',len(src),state['status'])
if __name__=='__main__':run()
