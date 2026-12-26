from acquire6 import get
k='DES-SN5YR_DIFFIMG.README'
p=get(k,'https://zenodo.org/records/14332953/files/'+k+'?download=1')
print(p.read_text()[:6000])
