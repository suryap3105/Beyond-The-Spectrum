"""Inventory direct files for the probability sample. Use public identifiers without local predictions."""
from pathlib import Path
import csv,requests,sys,io,zipfile,re,json,hashlib
V=Path(__file__).resolve().parent.parent/'verification'
def get():
    frame=list(csv.DictReader((V/'spectral_sampling.csv').open()))
    selected={r['parent']:r for r in frame if r['draw']=='True'}
    meta=V.parent/'v101_102r/sources/wise.csv'
    entries=[]
    with meta.open(encoding='utf-8-sig') as handle:
        for r in csv.DictReader(handle,skipinitialspace=True):
            k=re.sub('^SN *','',r['IAU name']).lower()
            if not k or k not in selected or r['Public']!='Y' or r['Spec. type']!='Object':continue
            dt=float(r['JD'])-2400000.5-float(selected[k]['start'])
            if -40<=dt<=90:
                entries.append(dict(token=selected[k]['token'],parent=k,day=dt,source=r['Source group'],id=r['Spec. ID'],file=r['Ascii file']))
    with (V/'public_metadata_only.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,['token','parent','day','source','id','file'])
        w.writeheader()
        w.writerows(entries)
    print(len(entries),'metadata entries',len(set(a['parent'] for a in entries)),'objects',flush=True)
    if '--public' not in sys.argv:return
    # Single public availability probe for the ten automated events. No uploads or credentials.
    names=sorted(k for k,r in selected.items() if r['decision']=='automatic')
    assert all(re.fullmatch('202[1-6][a-z]+',k) for k in names)
    a=requests.get('https://www.wiserep.org/search/spectra',params=dict(name=','.join(names),
                   format='csv',files_type='ascii',num_page=100,page=0),timeout=(10,45))
    stream=io.BytesIO(a.content)
    info={'status':a.status_code,'zip':zipfile.is_zipfile(stream),'requests':len(names)}
    if a.ok and info['zip']:
        with zipfile.ZipFile(stream) as archive:
            rows=list(csv.DictReader(io.StringIO(archive.read('wiserep_spectra.csv').decode('utf-8-sig')),skipinitialspace=True))
            if rows and all(re.sub('^SN *','',r['IAU name']).lower() in names and r['Public']=='Y' for r in rows):
                (V/'new_raw.zip').write_bytes(a.content)
                info['sha256']=hashlib.sha256(a.content).hexdigest()
    (V/'access.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':get()

