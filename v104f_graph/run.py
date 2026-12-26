"""Regenerate or verify V10.4F under the project interpreter."""
import sys,os,hashlib,re,json,ast,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
manifest=P/'checksums.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    assert sha(P/'design.json')==(P/'plan.sha256').read_text().strip()
    for p in P.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    for p in P.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            assert link.startswith('https://') or (P/link).is_file(),link
    status=json.loads((P/'status.json').read_text())
    assert status['passed']==0 and status['all_paired_passed']==0 and status['inputs']=='historical development only'
def hashes():
    return {p.name:sha(p) for p in sorted(P.iterdir()) if p.is_file() and p!=manifest and p.suffix in ('.py','.md','.json','.npz','.csv','.sha256')}
if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('run','verify','seal'):raise SystemExit('Choose run, verify or seal')
    assert sha(P/'design.json')==(P/'plan.sha256').read_text().strip()
    if sys.argv[1]=='run':
        env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        for step in 'base graph trees extensions score inference schedule stress transfer repeat audit'.split():
            subprocess.run([sys.executable,'-B','-u',str(P/(step+'_f.py'))],cwd=P.parent,env=env,check=True)
    check()
    if sys.argv[1] in ('run','seal'):
        manifest.write_text(json.dumps(hashes(),indent=2)+'\n',encoding='utf-8')
    assert hashes()==json.loads(manifest.read_text())
    print('Study files verified:',len(hashes()))
