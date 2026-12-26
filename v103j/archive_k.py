from source_k import *
import io,zipfile
def ps_get(v,live=False):
    url=v['links']['self']
    data=fetch(v['key'],url,live=live,minimum=v['size'])
    assert v['checksum']=='md5:'+hashlib.md5(data).hexdigest()
    return data
def get(live):
    a=json.loads(fetch('ps','https://zenodo.org/api/records/3974950'))
    def job(v):
        try:
            d=ps_get(v,live)
            if v['key'].endswith('zip'):
                t=zipfile.ZipFile(io.BytesIO(d));ls=t.namelist();print(ls[:4],len(ls));print(t.read(next(i for i in ls if i.endswith(('.dat','.txt','.DAT'))))[:400])
            else:print(d[:900])
        except Exception as ex:print(str(ex)[:120])
    def public(task):
        key,url=task
        try:
            r=fetch(key,url,live=live);print(key,len(r),r[:110],flush=True)
        except Exception as ex:print(key,str(ex)[:115],flush=True)
    with ThreadPoolExecutor(3) as p:
        tasks=[p.submit(job,v) for v in a['files']]
        list(p.map(public,[('gladeread','https://cdsarc.cds.unistra.fr/ftp/cats/VII/281/ReadMe'),('psread','https://cdsarc.cds.unistra.fr/ftp/cats/J/ApJ/905/94/ReadMe'),('gladeprobe','https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=VII/281/glade2&-out.all&-out.max=3'),('psprobe','https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=J/ApJ/905/94&-out.all&-out.max=3'),('psprobe2','https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=J/ApJ/905/93&-out.all&-out.max=3')]))
if __name__=='__main__':get('live' in sys.argv)
