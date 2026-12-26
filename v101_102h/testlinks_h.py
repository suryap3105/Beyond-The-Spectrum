from fetch_h import *
def sample(url):
    try:
        r=requests.get(url,timeout=(6,12),stream=True);raw=next(r.iter_content(320))
        print(url,r.status_code,r.url[-85:],repr(raw[:118]),flush=True)
        if r.status_code==200 and b'<html' not in raw.lower():print(raw[:320],flush=True)
        r.close()
    except Exception as e:print(url,str(e)[:62],flush=True)
if __name__=='__main__':
    name='J/A+A/651/A81/lc/09dh_phot.dat'
    opt=['https://cdsarc.cds.unistra.fr/ftp/'+name,'https://cdsarc.u-strasbg.fr/ftp/'+name,'https://vizier.cfa.harvard.edu/ftp/'+name,
          'https://cdsarc.cds.unistra.fr/ftp/J/A+A/651/A81/ReadMe','https://vizier.cfa.harvard.edu/viz-bin/nph-Cat/txt?'+name.replace('+','%2B'),
          'https://cdsarc.cds.unistra.fr/viz-bin/nph-Cat/txt?'+name.replace('+','%2B'),'https://vizier.cfa.harvard.edu/viz-bin/VizieR-5?-source=J/A%2bA/651/A81/table1&SN=09dh',
          'https://vizier.cds.unistra.fr/viz-bin/nph-Cat/txt?'+name.replace('+','%2B'),'https://cdsarc.cds.unistra.fr/ftp/cats/'+name]
    with ThreadPoolExecutor(3) as pool:list(pool.map(sample,opt))
