"""Detached local integrity record. No private key is retained."""
import base64,hashlib,json,sys
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey,Ed25519PublicKey
root=Path(__file__).resolve().parent
message='OANet 0.7.2 local inventory only\n'+hashlib.sha256((root/'manifest.sha256').read_bytes()).hexdigest()
p=root/'seal.json'
if sys.argv[1]=='seal':
    private=Ed25519PrivateKey.generate()
    body=dict(key=private.public_key().public_bytes_raw().hex(),message=message,
              signature=base64.b64encode(private.sign(message.encode())).decode())
    with p.open('x',encoding='utf8',newline='\n') as f:f.write(json.dumps(body,indent=2,sort_keys=True)+'\n')
elif sys.argv[1]!='verify':raise ValueError('unknown action')
env=json.loads(p.read_bytes())
if env['message']!=message:raise ValueError('inventory changed')
Ed25519PublicKey.from_public_bytes(bytes.fromhex(env['key'])).verify(base64.b64decode(env['signature'],validate=True),message.encode())
print('Inventory verified',env['key'])
