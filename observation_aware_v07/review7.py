"""Verify old and new signatures. Independent review requires an out-of-band authority and registry."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base7 import *
from engine7 import check,replay,signed,evaluate,validate_rows
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import cryptography
import datetime as dt

def upstream():
    with zipfile.ZipFile(I/'frozen.zip') as z:
        def data(k):return z.read('observation_aware_v06/'+k)
        need(h(data('manifest.json'))==OLD,'prior trust anchor')
        for name,value in json.loads(data('manifest.json')).items():need(h(data(name))==value,name)
        b=check('fd6d8d51f135db0ac4de7938c95163b6c37b8483ad688d965c6ec4ae7d2d54e3',json.loads(data('ledger/snapshot.json')))
        for name,value in b['files'].items():need(h(data('ledger/'+name))==value,name)
        need(not b['training'] and not b['independent'] and b['action']=='withhold' and digest(json.loads(data('ledger/context.json')))==b['context'],'prior status')
def confirm():
    upstream()
    outputs=read(D/'generated.json')
    for k,d in outputs.items():need(sha(D/k)==d,k)
    cases=read(D/'eligibility/evidence.json')
    validate_rows(cases)
    need(len(cases)==725 and not read(D/'eligibility/journal.json'),'unsigned modification')
    decisions=[evaluate(c)for c in cases]
    need(all(not r['eligible'] for r in decisions),'decision')
    saved=rows(D/'eligibility/decisions.csv')
    need(saved==[{k:str(x)for k,x in r.items()}for r in decisions],'state mismatch')
    return cases

def inventory(cases):
    return dict(scope='local OANet 0.7 inventory only',prior=OLD,eligibility=digest(cases),inputs=digest(snapshot(I)),
                output=digest(read(D/'generated.json')),decision='WITHHELD',independent=False,training=False,V11=False,
                code={p.name:sha(p)for p in sorted(D.glob('*.py'))},cryptography=cryptography.__version__)
def seal():
    cases=confirm();key=Ed25519PrivateKey.generate();pk=key.public_key().public_bytes_raw().hex()
    root=D/'signatures'
    dump(root/'public.json',dict(public=pk,authority=False))
    dump(root/'snapshot.json',signed(key,inventory(cases)))
    print(pk)
def verify():
    cases=confirm()
    pk=read(D/'signatures/public.json')['public']
    need(check(pk,read(D/'signatures/snapshot.json'))==inventory(cases),'signed inventory mismatch')
    return cases,pk
def journal(authority,registry,folder,receipt=None):
    cases,pk=verify()
    folder=Path(folder).resolve()
    need(not folder.is_relative_to(D) and not folder.is_relative_to(D.parent/'observation_aware_v06'),'use separate journal')
    files=sorted(folder.glob('*.json'))
    need([p.name for p in files]==[f'{i:08d}.json' for i in range(1,len(files)+1)],'receipt sequence')
    chain=[read(p) for p in files]
    if receipt:chain.append(read(Path(receipt)))
    result=replay(cases,authority,read(Path(registry)),chain,{pk})
    if receipt:dump(folder/f'{len(chain):08d}.json',chain[-1])
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['upstream']:upstream()
    elif args==['seal']:seal()
    elif args==['verify']:verify()
    elif len(args) in (4,5) and args[0]=='journal':journal(*args[1:])
    else:raise SystemExit('verify or journal PUBLIC_HEX SIGNED_REGISTRY EXTERNAL_DIRECTORY [SIGNED_RECEIPT]')
    if args[0] in ('upstream','verify'):print('Verified',args[0])
