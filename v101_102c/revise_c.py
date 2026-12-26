"""Retain past and newer TNS designations for conflicts. Do not overwrite older fields."""
from fetch_c import *
def acquire(live):
    for year in range(2018,2024):
        name='AT '+str(year)
        q=request('amendments/AT'+str(year),API+'resolver',live,dict(resolver='tns',name=name,nmax=200000),True,'list')
        print(year,len(q),flush=True)
if __name__=='__main__':acquire('live' in sys.argv)
