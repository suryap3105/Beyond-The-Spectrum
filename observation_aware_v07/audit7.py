"""Independent-process replay using archived inputs, blank output and isolated import/cache settings."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base7 import *
import tempfile,subprocess,ast
def invoke(exe,cwd,args):
    env=dict(os.environ)
    for k in ('PYTHONPATH','PYTHONHOME'):env.pop(k,None)
    blank=str(cwd/'cache')
    for k in ('HOME','USERPROFILE','XDG_CACHE_HOME','XDG_CONFIG_HOME','ASTROPY_CACHE_DIR','ASTROPY_CONFIG_DIR','MPLCONFIGDIR','TMP','TEMP'):
        env[k]=blank
    (cwd/'cache').mkdir(exist_ok=True)
    subprocess.run([str(exe),'-I','-B','-X','utf8',*args],cwd=cwd,check=True,env=env)
def clean(signer):
    signer=Path(signer).resolve()
    expected=read(D/'generated.json')
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'isolated';p.mkdir()
        for src in [*D.glob('*.py'),D/'versions.json',D/'dependence_contract.md',D/'stats_instructions.md',D/'reader7.md']:
            shutil.copyfile(src,p/src.name)
        shutil.copytree(I,p/'inputs')
        need(not any((p/k).exists()for k in expected),'prior results')
        need(not (p/'generated.json').exists() and snapshot(p/'inputs')==snapshot(I),'inputs changed')
        invoke(signer,p,['review7.py','upstream'])
        invoke(sys.executable,p,['build7.py','export','fresh.json'])
        results=read(p/'fresh.json')
        need(results==expected,'mismatch '+str([k for k in set(results)|set(expected) if results.get(k)!=expected.get(k)]))
        for k,sha0 in results.items():need(sha(D/k)==sha0,k)
        with zipfile.ZipFile(D/'independent_review/statistics.zip')as z:z.extractall(p/'portable')
        invoke(sys.executable,p/'portable',['challenge7.py'])
        print('Clean replay verified',len(expected),digest(expected))
def verify(create=False):
    root=D.parent/'observation_aware_v06'
    need(sha(root/'manifest.json')==OLD,'baseline')
    for k,d in read(root/'manifest.json').items():need(sha(root/k)==d,k)
    for k,d in read(D/'generated.json').items():need(sha(D/k)==d,k)
    for p in D.rglob('*.py'):ast.parse(p.read_text(encoding='utf8'))
    for p in D.rglob('*.md'):
        for u in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if not u.startswith(('https://','http://','#')):need((p.parent/u.split('#')[0]).exists(),u)
    files=snapshot(D)
    for file in ('RELEASE.sha256','manifest.json'):files.pop(file,None)
    if create:
        dump(D/'manifest.json',files)
        put(D/'RELEASE.sha256',sha(D/'manifest.json')+'\n')
    need(files==read(D/'manifest.json') and sha(D/'manifest.json')==(D/'RELEASE.sha256').read_text().strip(),'changed release')
    print('Verified',len(files),'files',sha(D/'manifest.json'))
if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)==2 and a[0]=='clean':clean(a[1])
    elif a in ([],['seal']):verify(bool(a))
    else:raise SystemExit('audit7.py [clean SIGNING_PYTHON | seal]')
