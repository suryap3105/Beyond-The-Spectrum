"""Temporary local technical key. No personal or scientific signature."""
from pathlib import Path
import json,sys,hashlib,base64
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey,Ed25519PublicKey
def sign(msg):
    sk=Ed25519PrivateKey.generate()
    return dict(message=msg,key=sk.public_key().public_bytes_raw().hex(),signature=base64.b64encode(sk.sign(msg.encode())).decode())
def verify(x,message):
    if x['message']!=message:raise ValueError('changed manifest')
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(x['key'])).verify(base64.b64decode(x['signature'],validate=True),message.encode())
if sys.argv[1]=='fixture':
    body=json.load(sys.stdin)
    if body['reviewer']!='TEST_ONLY' or body['reason']!='SYNTHETIC':raise ValueError('test only')
    print(json.dumps(sign(json.dumps(body,sort_keys=True,separators=(',',':')))))
else:
    d=Path(__file__).resolve().parent
    msg='OANet 0.7.3 technical inventory only\n'+hashlib.sha256((d/'manifest.sha256').read_bytes()).hexdigest()
    file=d/'seal.json'
    if sys.argv[1]=='seal':
        with file.open('x',encoding='utf-8',newline='\n')as f:f.write(json.dumps(sign(msg),indent=2)+'\n')
    verify(json.loads(file.read_bytes()),msg)
