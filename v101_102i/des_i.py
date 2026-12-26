"""Select real, publicly released Dark Energy Survey light curves only."""
from fetch_i import *
def tree(live):
    lock()
    a=json.loads(fetch('des_files','https://api.github.com/repos/BrunoSanchez/DES-SN-DR/git/trees/HEAD',dict(recursive='1'),live=live))
    assert not a['truncated']
    url='https://raw.githubusercontent.com/BrunoSanchez/DES-SN-DR/'+a['sha']+'/dessndr/data.py'
    v=fetch('des_link',url,live=live).decode()
    import re
    link=re.search(r'https://github.com/[a-zA-Z0-9-]+/DES-SN5YR',v,re.I)
    print([l for l in v.splitlines() if 'github.com/' in l][:4])
    if not link:return
    a=json.loads(fetch('des_tree','https://api.github.com/repos/'+link[0].split('.com/')[1]+'/git/trees/HEAD',dict(recursive='1'),live=live))
    assert not a['truncated']
    t={r['path']:r for r in a['tree'] if r['type']=='blob' and ('0_DATA' in r['path'] or r['path'].endswith('HEAD.FITS.gz'))}
    return a['sha'],t
def source(live,part):
    commit,t=tree(live);prefix='0_DATA/DES-SN5YR_DES/DES-SN5YR_DES'
    p=prefix+part
    raw=fetch('des'+part,'https://raw.githubusercontent.com/des-science/DES-SN5YR/'+commit+'/'+p,live=live)
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==t[p]['sha']
    if part=='.README':return raw.decode()
    from astropy.io import fits
    import io
    return fits.open(io.BytesIO(gzip.decompress(raw)),memmap=False)[1].data
def inspect(live):
    from collections import Counter
    h=source(live,'_HEAD.FITS.gz')
    print(Counter(h.SNTYPE) if hasattr(h,'SNTYPE') else Counter(h['SNTYPE'].tolist()))
    print(h.names[:38]);print(source(live,'.README')[:1650])
    import numpy as np
    if np.isin(h['SNTYPE'],[32,33]).any():
        p=source(live,'_PHOT.FITS.gz');print(p.names)
if __name__=='__main__':inspect('live' in sys.argv)
