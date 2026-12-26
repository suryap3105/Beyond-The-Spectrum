from source_k import *
def gal(live=False):
    params={'-source':'VII/281/glade2','-out':'RAJ2000,DEJ2000,Dist,z,Bmag,Flag2,PGC','-out.max':'400000','Flag1':'G','Bmag':'<16.0','z':'0.003..0.12'}
    b=fetch('bright_galaxies','https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',params,live=live,minimum=2000)
    return b.decode('latin1')
if __name__=='__main__':
    g=gal('live' in sys.argv)
    print(len(g),g.count('\n'),[v for v in g.splitlines() if v and not v.startswith('#')][:5],g[-160:])
