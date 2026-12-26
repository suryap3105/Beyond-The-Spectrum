"""Offline reader utility. No access to a roster or event names."""
import sys,json,base64,hashlib,getpass,zipfile
from pathlib import Path
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
def encode(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sign(packet,draft,pem,target):
    with zipfile.ZipFile(packet) as z:
        form=json.loads(z.read('response.json'))
    a=json.loads(draft.read_bytes())
    if set(a)!=set(form) or a['packet_id']!=form['packet_id'] or not a['reader_id'].strip():raise ValueError('wrong case or fields')
    body=dict(response=a,packet_hash=hashlib.sha256(packet.read_bytes()).hexdigest())
    pw=getpass.getpass("Key password, blank for unencrypted PEM ")
    sk=load_pem_private_key(pem.read_bytes(),pw.encode() if pw else None)
    if not isinstance(sk,Ed25519PrivateKey):raise ValueError('Ed25519 key needed')
    with target.open('xb') as stream:stream.write(encode(dict(body=body,signature=base64.b64encode(sk.sign(encode(body))).decode())))
if __name__=='__main__':sign(*map(Path,sys.argv[1:]))
