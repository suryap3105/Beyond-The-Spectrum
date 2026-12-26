"""Cohort-specific GCN spectra search by exact aliases. Never count an unverified text hit."""
from archive_d import *
import tarfile
URL='https://gcn.nasa.gov/circulars/archive.json.tar.gz'
def bulk(live):
    p=S/'gcn/archive.tar.gz';p.parent.mkdir(exist_ok=True);meta=p.with_name('archive.json')
    if meta.exists():assert sha(p)==json.loads(meta.read_text())['sha256']
    else:
        if not live:raise FileNotFoundError(p)
        a=requests.get(URL,timeout=(15,125));a.raise_for_status()
        assert a.content.startswith(b'\x1f\x8b')
        p.write_bytes(a.content);meta.write_text(json.dumps(dict(url=URL,utc=stamp(),sha256=sha(p)),indent=2))
    return p
def search(live,new=False):
    p=bulk(live)
    names=df(C/'results/reconciled.csv').parent
    if new:
        assert (R/'predictions.json').exists()
        names=pd.concat([names,df(R/'requests.csv').parent])
    keys={k.lower():k for k in names.index}
    keys.update({v.lower():k for k,v in names.items()})
    seen=[];pattern=re.compile(r'(?<![a-z0-9])(?:sn|at)?(20(?:1[89]|2[0-5])[a-z]+|ztf[12][0-9][a-z]{7})(?![a-z0-9])',re.I)
    with tarfile.open(p,'r|gz') as f:
        for info in f:
            if not info.isfile() or not info.name.endswith('.json'):continue
            data=json.load(f.extractfile(info))
            if not isinstance(data,dict):raise ValueError(info.name)
            body=data.get('body','');text=data.get('subject','')+'\n'+body
            num=data.get('circularId',info.name.split('/')[-1].split('.')[0])
            if str(num)=='26422':print('26422',list(data.keys()),body[:90],flush=True)
            oids=set(keys[z.lower()] for z in pattern.findall(text) if z.lower() in keys)
            for oid in sorted(oids):
                seen.append(dict(object_id=oid,parent=names.at[oid],circular=num,subject=data.get('subject',''),spectral_hint=bool(re.search('spectr|classif|SNID',text,re.I)),
                     source='https://gcn.nasa.gov/circulars/'+str(num),member=info.name))
    t=pd.DataFrame(seen)
    t.to_csv(R/('gcn_all.csv' if new else 'gcn_prior.csv'),index=False)
    print(len(t),t.object_id.nunique(),flush=True)
    if not new:print(t[t.spectral_hint][['parent','circular']].head(30).to_string(index=False))
if __name__=='__main__':search('live' in sys.argv,'all' in sys.argv)
