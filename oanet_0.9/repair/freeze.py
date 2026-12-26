"""Capture immutable starting inputs, including ignored local assets."""
import subprocess, hashlib, json, datetime
from pathlib import Path as P

def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

if __name__=='__main__':
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    assert head=='cff646accc07b5b4ed947cf1396ed3c703451a75'
    paths=list(map(P,subprocess.check_output(['git','ls-files'],text=True).splitlines()))
    for pattern in ['data/*.parquet','tmp/observed/*.zip','tmp/templates*.zip','tmp/sage_templates/*','output/*.zip','output/*.bundle']:
        paths.extend(p for p in P().glob(pattern) if p.is_file())
    f=P('verification/v2/inputs.json')
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x') as stream:
        json.dump(dict(start=head,date=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          files={p.as_posix():sha(p) for p in sorted(paths)}),stream,indent=2)
