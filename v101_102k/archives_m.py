from fetch_m import *
def task(k):
    if k.startswith('sne'):
        u='https://api.github.com/repos/astrocatalogs/'+k+'/git/trees/HEAD'
        p=dict(recursive='1')
    elif k=='gladeinfo':
        u='https://cdsarc.cds.unistra.fr/ftp/cats/VII/281/ReadMe';p=None
    elif k=='nsa':
        u='https://data.sdss.org/sas/dr17/sdss/atlas/v1/';p=None
    else:u='https://vizier.cfa.harvard.edu/viz-bin/asu-tsv';p={'-source':'VII/281/glade2','-out':'RAJ2000,DEJ2000,Dist,z,Bmag,Flag2,PGC','-out.max':'550000','Flag1':'G','Flag2':'3','z':'0.003..0.12','Bmag':'16.0..18.0'}
    try:
        v=fetch(k,u,p,live='live' in sys.argv,minimum=500)
        print(k,len(v),v[:60],flush=True)
    except Exception as e:print(str(e)[:110],flush=True)
if __name__=='__main__':
    lock()
    with ThreadPoolExecutor(3) as w:list(w.map(task,['sne-2005-2009','sne-2000-2004','sne-1990-1999','gladeinfo','nsa']+([] if (S/'glade.gz').exists() else ['faint'])))
