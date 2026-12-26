"""Technical signing only. Ephemeral Ed25519 key, never a scientific reviewer."""
import hashlib,json,sys,base64
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey,Ed25519PublicKey

def check(env):
    key=Ed25519PublicKey.from_public_bytes(bytes.fromhex(env['key']))
    key.verify(base64.b64decode(env['signature'],validate=True),env['message'].encode())

def main(action):
    if action=='environment':
        from importlib.metadata import version
        for line in Path(__file__).with_name('requirements-signing.txt').read_text().splitlines():
            name,pin=line.split('==')
            if version(name)!=pin:raise ValueError(name+' dependency changed')
        return
    if action=='check':
        check(json.load(sys.stdin))
        return
    root=Path(__file__).resolve().parent
    p=root/'seal.json'
    message='OANet 0.7.1 local technical inventory only\n'+hashlib.sha256((root/'manifest.sha256').read_bytes()).hexdigest()
    if action=='seal':
        key=Ed25519PrivateKey.generate()
        record=dict(message=message,key=key.public_key().public_bytes_raw().hex(),
                    signature=base64.b64encode(key.sign(message.encode())).decode())
        check(record)
        with p.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(record,sort_keys=True,indent=2)+'\n')
    if action not in ('verify','seal'):raise ValueError(action)
    env=json.loads(p.read_bytes())
    if env['message']!=message:raise ValueError('inventory changed')
    check(env)
    print('Verified inventory',env['key'])

if __name__=='__main__':main(sys.argv[1])
