from acquire import get
def download():
 get('lc.tgz','https://zenodo.org/records/15878383/files/lc.tgz?download=1')
 get('cmfgen.json.gz','https://zenodo.org/api/records/15878383')
 get('published.json.gz','https://api.crossref.org/works/10.3847/1538-4357/ae32f8')
 get('sedona.json.gz','https://api.datacite.org/dois?query=creators.name:Yadavalli%20AND%20titles.title:Supernovae&page%5Bsize%5D=100')
if __name__=='__main__':download()
