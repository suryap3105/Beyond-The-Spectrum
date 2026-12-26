"""Step D. Positive membership proof from an allowed partition only."""
import hashlib, json, subprocess, sys
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/'oanet_0.8'
R=ROOT/'risk_control'/'run'
OUT=HERE/'results'
PRE='548b6bc6132210beaf9606f99d8e3107a656507d'
CFG='2ac46334f0c6c6de7e5cab826c15809ac419474df25aeda6430e3edfb194d57b'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''): h.update(x)
    return h.hexdigest()
def git(*args):
    return subprocess.check_output(['git','-C',str(HERE),*args])
def assert_plan():
    if not __debug__:raise RuntimeError("Assertions required")
    for name in ['D_config.json','D_PREREGISTRATION.md']:
        assert git('show',PRE+':'+name)==(HERE/name).read_bytes()
    assert digest(HERE/'D_config.json')==CFG
    for name in HERE.glob('*.py'):
        assert git('show','HEAD:'+name.name)==name.read_bytes()
    return json.loads((HERE/'D_config.json').read_text())
def write(name,records):
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(OUT/name,index=False,lineterminator='\n')
def frame():
    cfg=assert_plan()
    keys=cfg['seal']
    receipt=OLD/'preregistration/FINAL_LOCK.json'
    assert digest(receipt)==keys['receipt_sha256']
    rec=json.loads(receipt.read_text())
    assert rec['shared_ids']==rec['shared_parents']==0 and not rec['metrics_run']
    dev=OLD/'data/processed/development.parquet'
    assert digest(dev)==rec['development_sha256']
    clear=pd.read_parquet(dev,columns=['parent','oid']).drop_duplicates()
    assert len(clear)==rec['development_parents'] and not clear.isna().any().any()
    assert clear.parent.is_unique and clear.oid.is_unique
    dev_id=clear.set_index('parent').oid
    for file,key in [('protocol','protocol_sha256'),('thresholds','thresholds_sha256')]:
        assert digest(R/(file+'.json'))==keys[key]
    spec=json.loads((R/'protocol.json').read_text())
    seal=json.loads((R/'thresholds.json').read_text())
    assert seal['protocol']==keys['protocol_sha256']
    assert digest(R/'parents.parquet')==spec['files']['parents.parquet']
    assert digest(R/'locked.parquet')==seal['decisions']
    full=pd.read_parquet(R/'parents.parquet',columns=['parent','oid','role','survey','source','year','block'])
    if 'parent' in full.columns:full=full.set_index('parent')
    assert full.index.name=='parent' and full.index.str.casefold().is_unique
    assert full.oid.dropna().str.casefold().is_unique
    found=full.index.isin(dev_id.index)
    by_id=full.oid.isin(dev_id.values)
    full['exact']=full.oid.notna()&full.index.to_series().map(dev_id).eq(full.oid)
    full['ambiguous']=(found|by_id)&~full.exact
    full['unknown']=~(found|by_id)
    full['no_survey_id']=full.oid.isna()
    assert (full.exact.astype(int)+full.ambiguous+full.unknown==1).all()
    rows=full.groupby(['role','block','survey'],sort=True).agg(n=('oid','size'),exact=('exact','sum'),unmatched=('unknown','sum'),partial_or_conflict=('ambiguous','sum'),missing_oid=('no_survey_id','sum')).reset_index()
    return cfg,spec,seal,dev_id,rows,full[full.exact].copy()
def preflight():
    cfg,spec,seal,keys,table,safe=frame()
    write('identity_by_role.csv',table)
    print(table.to_string(index=False))
    grants={}
    for role,expected in [('calibration',499),('2021-23',2764)]:
        t=table[(table.block==role)&(table.survey=='ZTF')]
        grants[role]=bool(len(t)==1 and t.n.iloc[0]==t.exact.iloc[0]==expected)
    record=dict(preregistration=PRE,configuration=CFG,script_commit=git('rev-parse','HEAD').decode().strip(),
        certified_development=len(keys),R1_manifest=int(table.n.sum()),exact_pairs=int(table.exact.sum()),
        not_certified=int(table.n.sum()-table.exact.sum()),fully_certified_roles=grants,
        R1_all_roles_certified=bool(table.n.equals(table.exact)),G7_access=False,V11_access=False)
    (OUT/'identity.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)
if __name__=='__main__':preflight()
