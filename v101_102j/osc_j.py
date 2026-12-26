from literature_j import *
def osc(n,live=False):
    y=int(n[2:6]) if n.startswith('SN') else 2010 if n in ('iPTF13bvn','PTF12hni','LSQ14efd') else 2015
    a=y//5*5;url=f'https://raw.githubusercontent.com/astrocatalogs/sne-{a}-{a+4}/master/{n}.json'
    key='osc_'+n
    if (S/(key+'.gz')).exists():return json.loads(fetch(key,url))[n]
    if not live:return {}
    r=requests.get(url,timeout=20)
    if not r.ok:
        print(n,r.status_code,flush=True);return {}
    raw=r.content
    data=json.loads(raw);assert n in data
    dest=S/(key+'.gz');dest.write_bytes(gzip.compress(raw,mtime=0))
    (S/(key+'.json')).write_text(json.dumps(dict(request=dict(url=url,params=None,post=False),hash=sha(dest),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
    return data[n]
def run():
    def check(n):
        try:
            d=osc(n,'live' in sys.argv)
            if d:print(n,[v['value'] for v in d.get('claimedtype',[])],len(d.get('spectra',[])),flush=True)
        except Exception as ex:print(n,str(ex)[:80])
    with ThreadPoolExecutor(3) as pool:list(pool.map(check,[n for n,*_ in select()]))
if __name__=='__main__':run()
