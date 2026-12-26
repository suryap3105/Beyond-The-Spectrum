from fetch_h import *
if __name__=='__main__':
    domain='https://cdsarc.cds.unistra.fr'
    def sample(url):
        try:
            r=requests.get(url,timeout=(6,15))
            print(url,r.status_code,r.url[:130],len(r.content),re.sub(r'\s+',' ',re.sub('<[^>]+>',' ',r.text))[:220],flush=True)
            if url.endswith('A81/ReadMe'):print(re.findall('href="([^"]+)',r.text)[-16:],flush=True)
            if r.ok and '09dh_phot' in url and '<html' not in r.text[:500].lower():(S/('sample'+hashlib.sha256(url.encode()).hexdigest()[:6]+'.txt')).write_bytes(r.content)
        except Exception as e:print(str(e)[:60])
    l='/J/A+A/651/A81/lc/09dh_phot.dat'
    targets=[domain+'/viz-bin/cat2?q=_id:J_A%2BA_651_A81&size=1',domain+'/ftp/J/A+A/651/A81/ReadMe',domain+'/ftp/',domain+'/viz-bin/ReadMe/J/A+A/651/A81?format=html&tex=true',
       'https://cdsarc.cds.unistra.fr/ftp/attach/J/A+A/651/A81/', 'https://cdsarc.cds.unistra.fr/ftp/attach'+l,
       'https://vizier.cds.unistra.fr/ftp'+l,'https://cdsarc.u-strasbg.fr/ftp/cats'+l,
       'https://cdsarc.cds.unistra.fr/viz-bin/getCat0?cat=J/A%2bA/651/A81',
       'https://cdsarc.cds.unistra.fr/ftp/J/A+A/651/A81/lc/09dh_phot.dat.gz',
       'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/A%2BA/651/A81/lc&-out.max=unlimited']
    with ThreadPoolExecutor(3) as pool:list(pool.map(sample,targets))
