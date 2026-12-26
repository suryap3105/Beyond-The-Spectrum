"""Use the published spectroscopy log independently of reference-shape availability."""
from palomar_v import *
from urllib.parse import quote
import re,csv
from collections import defaultdict
def select(live):
    a=paper('2210.09402')['main.tex'].splitlines()
    b=paper('1807.00100')['tables/spectral_log_0_new.tex'].splitlines()
    db=defaultdict(list)
    for repo in ['sne-2005-2009','sne-2010-2014','sne-2015-2019']:
        if repo=='sne-2005-2009':raw=fetch('tree_'+repo,'https://api.github.com/repos/astrocatalogs/'+repo+'/git/trees/HEAD',dict(recursive='1'),live=live)
        else:raw=gzip.decompress((I/'sources'/('tree_'+repo+'.gz')).read_bytes())
        data=json.loads(raw);assert not data['truncated']
        for row in data['tree']:
            s=re.fullmatch(r'i?PTF(\d\d[a-z]+)\.json',row['path'],re.I)
            if s:db[s[1].lower()].append((repo,data['sha'],row['path']))
    sources={}
    for l in b:
        s=re.match(r'\s*(\d\d[a-z]+)\s*&\s*(Ib|Ic)\s*&',l)
        if s:sources[s[1]]=dict(suffix=s[1],reg_type='SN '+s[2],log=True)
    for l in a[163:171]:
        oid,ty,ra,de=[t.strip() for t in l.split('&')[:4]]
        key=oid.split('PTF')[-1]
        rec=sources.setdefault(key,dict(suffix=key,reg_type='SN '+ty,log=False))
        rec.update(ra=float(ra),dec=float(de),published='SN '+ty)
    print('targets',len(sources),'records',sum(len(db[k]) for k in sources),flush=True)
    def recover(k):
        data=sources[k];opts=db[k];data['files']=len(opts)
        if len(opts)==1:
            repo,sha0,path=opts[0];url='https://raw.githubusercontent.com/astrocatalogs/'+repo+'/'+sha0+'/'+quote(path)
            try:
                obj=next(iter(json.loads(fetch('ptf_'+k,url,live=live)).values()))
                data['aliases']='|'.join(v['value'] for v in obj.get('alias',[]))
                data['labels']='|'.join(v['value'] for v in obj.get('claimedtype',[]))
                if obj.get('ra') and obj.get('dec'):data['RAraw']=obj['ra'][0]['value'];data['DEraw']=obj['dec'][0]['value']
                for band in 'gr':
                    data[band]=len(set(t.get('time') for t in obj.get('photometry',[]) if t.get('band')==band and 'upperlimit' not in t))
            except Exception as ex:data['error']=str(ex)[:120]
        return data
    with ThreadPoolExecutor(3) as w:v=list(w.map(recover,sources))
    with (D/'ptf.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=sorted(set().union(*(set(t) for t in v))));wr.writeheader();wr.writerows(v)
    print('available',[(t['suffix'],t['g'],t['r']) for t in v if min(t.get('g',0),t.get('r',0))>=3],flush=True)
    print('errors', [t['error'] for t in v if 'error' in t][:3])
if __name__=='__main__':select('live' in sys.argv)
