from fetch_h import *
from urllib.parse import urlencode
if __name__=='__main__':
    def tap(query):
        return 'https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync?'+urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query))
    code='J/A+A/651/A81'
    targets={'ptf.meta':tap("SELECT table_name,description FROM TAP_SCHEMA.tables WHERE table_name like '%651/A81%'"),
         'ptf.cat.html':'https://cdsarc.cds.unistra.fr/viz-bin/cat/'+code,
         'ptf_data.txt':'https://cdsarc.cds.unistra.fr/ftp/cats/'+code+'/ReadMe',
         'ptf2.tsv':'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/A%2BA/651/A81&-out.max=unlimited',
         'ptf3.tsv':'https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=J/A%2BA/651/A81&-out.max=unlimited',
         'ptf4.txt':'https://cdsarc.cds.unistra.fr/ftp/J/A%2bA/651/A81/ReadMe'}
    grab(targets,'ptf_lookup.json')
