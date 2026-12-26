"""Read-only gate checks. No imports of archived project modules."""
import hashlib, json, subprocess
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
ROOT=REPO.parent
R1=ROOT/'risk_control/run'
OUT=HERE/'artifacts'
REG='279f220fabeff9f1fc18e6e7cba91bbb05ebaa1f'
CONFIG='f291b202939a04c11599b9f4adf988c4043e4919f0dad36e8fa3fbe3f92eba8d'
def git(*args):
    return subprocess.check_output(['git','-C',str(REPO),*args])
def sha(data):
    return hashlib.sha256(data).hexdigest()
def check(path,h):
    payload=path.read_bytes()
    if sha(payload)!=h:raise ValueError('Source digest mismatch: '+path.name)
    return payload
def mjd(date):
    return (pd.Timestamp(date)-pd.Timestamp('1858-11-17'))/pd.Timedelta(days=1)
def save(name,table):
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT/name,index=False,lineterminator='\n')
def write(name,value):
    (OUT/name).write_bytes((json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
def hashes(names):
    return {name:sha((OUT/name).read_bytes()) for name in names}
def require():
    if not __debug__:raise RuntimeError('Assertions required')
    cfg=json.loads(check(REPO/'F_CONFIG.json',CONFIG))
    for doc in ['F_CONFIG.json','F_PREREGISTRATION.md']:
        assert git('show',REG+':'+doc)==(REPO/doc).read_bytes()
    for script in HERE.glob('*.py'):
        assert git('show','HEAD:F/'+script.name)==script.read_bytes()
    assert not any(cfg['authorization'][x] for x in ['fit','score','calibrate','outer_evaluation','external_access','V11'])
    p=json.loads(check(REPO/'P_CONFIG.json',cfg['P_sha256']))
    old=json.loads(check(REPO/'P/metadata/checks.json',p['audit']['metadata_checks_sha256']))
    assert git('show',cfg['approved_P']+':P_CONFIG.json')==(REPO/'P_CONFIG.json').read_bytes()
    spec=json.loads(check(R1/'protocol.json',p['sha256_R1']['protocol.json']))
    check(R1/'parents.parquet',p['sha256_R1']['parents.parquet'])
    check(REPO/'P/metadata/identity_ledger.csv',old['outputs']['identity_ledger.csv'])
    return cfg,p,old,spec
def roles():
    a=pd.read_parquet(R1/'parents.parquet',columns=['parent','oid','source','survey','role','block','start','year'])
    if 'parent' not in a:a=a.reset_index()
    a=a.reset_index(drop=True)
    f=pd.read_csv(REPO/'P/metadata/identity_ledger.csv')
    assert len(a)==len(f)==7203 and a.parent.is_unique
    assert all((a[k].astype(str)==f[k].astype(str)).all() for k in ['role','survey','source','block'])
    assert np.array_equal(f.manifest_row,np.arange(1,len(a)+1))
    a['manifest_row']=f.manifest_row
    a['prior_certified']=f.included
    return a.set_index('manifest_row')
def code():
    return dict(registration=REG,config_sha256=CONFIG,implementation=git('rev-parse','HEAD').decode().strip(),
                programs={p.name:sha(p.read_bytes()) for p in HERE.glob('*.py')},
                python=__import__('platform').python_version(),numpy=np.__version__,pandas=pd.__version__,
                fitting=False,scoring=False,evaluation=False)
