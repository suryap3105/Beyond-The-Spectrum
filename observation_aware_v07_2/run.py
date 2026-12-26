"""Offline verification, independent replay and local inventory of the corrected analysis."""
import sys,subprocess,platform,importlib.metadata,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
F=V.with_name('observation_aware_v07_followup')
SIG=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
PINS=[
    (V/'manifest.json','dba17189da4ad79b6d97122303e5dce4a82bf61ee5a1960ff1b96858193abdf5',335),
    (F/'inventory.json','0120239fca7ce730f75f60fcf452e9454c913a236fdaef6d01c9f11451cadf4e',51),
    (A/'inventory.json','0721a5a4297d4a20a48be6d82bb478c26dd25b51529544f31dc79157bef8eeb8',54),
    (R/'manifest.sha256','9f4e0a3b85de51ced80046a69faeea151fbe3a05d59f3bc4a093a75bb81efffa',272)]
def signer(script,action):
    subprocess.run([str(SIG),'-I','-B','-X','utf8',str(script),action],check=True)
def parents():
    checked={}
    for p,h,count in PINS:
        need(sha(p)==h,str(p))
        index=load(p) if p.suffix=='.json' else read_manifest(p)
        need(len(index)==count,'wrong manifest size')
        for k,v in index.items():
            f=p.parent/k
            need(f.resolve().is_relative_to(p.parent.resolve()) and sha(f)==v,str(f))
        checked[p.parent.name]=count
    need(load(R/'seal.json')['key']==SEAL,'0.7.1 key')
    signer(R/'signatures.py','verify')
    return checked

def read_manifest(p):
    listing={}
    for line in p.read_text(encoding='utf8').splitlines():
        h,name=line.split('  ',1)
        need(name not in listing,'duplicate input '+name)
        listing[name]=h
    return listing
def inventory():
    files={}
    for p in sorted(L.rglob('*')):
        rel=p.relative_to(L)
        if rel.parts[0] in ['work','.git','__pycache__'] or rel.as_posix() in ('manifest.sha256','seal.json'):continue
        if p.is_file():files[rel.as_posix()]=sha(p)
    return files
def fingerprint(index):
    return hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest()
def check_equal(expected,actual):
    missing=sorted(k for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k))
    need(not missing,'file mismatch '+str(missing[:10]))
def generate(out):
    from extract import run
    from analysis import analyze
    need(not out.exists() or not list(out.iterdir()),'destination must be empty')
    run(out)
    analyze(out)
def environment():
    deps={'python':platform.python_version()}
    for line in (R/'requirements-lock.txt').read_text().splitlines():
        n,v=line.split('==')
        deps[n]=importlib.metadata.version(n)
        need(deps[n]==v,'dependency drift '+n)
    return deps
def main(action):
    need(action in ['verify','test','build','replay','seal'],'unknown command')
    manifest=L/'manifest.sha256'
    sealed=(L/'seal.json').exists()
    if action in ('build','seal'):need(not sealed and not manifest.exists(),'refusing to overwrite inventory')
    if action=='verify':need(sealed,'missing seal')
    if sealed:
        signer(L/'sign.py','verify')
        check_equal(read_manifest(manifest),inventory())
    old=parents()
    versions=environment()
    output=L/'results'
    if action=='build':generate(output)
    if action in ['replay','seal']:
        with tempfile.TemporaryDirectory(prefix='oanet_072_') as tmp:
            generate(Path(tmp))
            reproduced=scan(Path(tmp))
    from checks import test
    checked=test(output)
    current=scan(output)
    print('Passed',len(checked),'audit groups. Verified',sum(old.values()),'predecessor entries.',flush=True)
    if action in ['replay','seal']:
        check_equal(current,reproduced)
        print('Exact offline replay',len(current),'outputs.',flush=True)
    if action=='seal':
        save(L/'verification.json',dict(release='OANet 0.7.2',dependencies=versions,predecessors=old,
            checks=checked,inputs=fingerprint(scan(SRC)),outputs=fingerprint(current),replayed=len(current),
            mismatches=[],qualification='WITHHELD',technical_signature_only=True))
        listing=inventory()
        write(manifest,''.join(h+'  '+name+'\n' for name,h in listing.items()))
        signer(L/'sign.py','seal')
        check_equal(read_manifest(manifest),inventory())
        print(len(listing),'files sealed. SHA256',sha(manifest))
    elif sealed:
        doc=load(L/'verification.json')
        need(doc['outputs']==fingerprint(current) and doc['inputs']==fingerprint(scan(SRC))
            and doc['dependencies']==versions and doc['checks']==checked and doc['predecessors']==old,'verification drift')
        print('Verified inventory SHA256',sha(manifest))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'verify')
