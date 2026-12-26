"""Local custodian state. Windows user-scoped DPAPI. Reader packets never contain the map."""
from evidence.common import *
import ctypes as c
import secrets,zipfile,re

class Blob(c.Structure):
    _fields_=[('length',c.c_uint32),('data',c.c_void_p)]

def protect(data,encrypt):
    buf=c.create_string_buffer(data)
    src=Blob(len(data),c.cast(buf,c.c_void_p));result=Blob()
    dll=c.windll.crypt32
    fn=dll.CryptProtectData if encrypt else dll.CryptUnprotectData
    if not fn(c.byref(src),None,None,None,None,1,c.byref(result)):
        raise c.WinError()
    try:
        return c.string_at(result.data,result.length)
    finally:
        c.windll.kernel32.LocalFree(c.c_void_p(result.data))

def cases():
    return sorted([r['name'] for r in rows(O/'new_leads.csv')]+[r['parent'] for r in rows(V/'spectroscopy/reports/curator.csv')])

def mapping():
    p=ROOT/'custodian/cases.dpapi'
    return json.loads(protect(p.read_bytes(),False))

def initialize():
    p=ROOT/'custodian/cases.dpapi'
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        vault={n:'BLIND-'+secrets.token_hex(10) for n in cases()}
        with p.open('xb') as f:f.write(protect(encode(vault).encode(),True))
    check=mapping()
    need(sorted(check)==cases() and len(set(check.values()))==16,'custody')

def scan(p):
    with zipfile.ZipFile(p) as z:
        need(not z.comment and len(set(z.namelist()))==len(z.namelist()),'hidden or duplicate content')
        for entry in z.infolist():
            need(not entry.extra and not entry.comment and re.fullmatch(r'(manifest\.json|form\.json|array_\d+\.csv)',entry.filename),'packet content')
            value=z.read(entry).decode('utf8')
            need(not re.search(r'(?i)(?<![a-z0-9])(Ib|Ic|Ic[-_]BL|Ibn|IIb|Ib/c)(?![a-z0-9])|priority|previous.result|velocity|OANet|\.dpapi|\.fits|\.pdf',value),'leakage')
            need(not any(n.lower() in value.lower() for n in cases()),'identifier leak')
            if entry.filename.endswith('.csv'):
                need(re.fullmatch(r'[0-9eE.,+\n\- infNaAN]+',value),'non-numeric metadata')
        info=json.loads(z.read('manifest.json'))
        need(p.stem==info['packet_id'] and set(z.namelist())=={'manifest.json','form.json'}|{x['file'] for x in info['arrays']},'packet binding')
        for r in info['arrays']:
            need(digest(z.read(r['file']))==r['array_sha256'],'array checksum')
