"""Check the distribution of spectroscopic fields in the published catalog."""
from sources_v import *
def lookup(live):
    return fetch('spectral_table','https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',{'-source':'J/A+A/618/A37','-out.max':'10000','-out.all':''},live=live).decode('latin1')
if __name__=='__main__':
    t=lookup('live' in sys.argv)
    print(len(t));print([line[:120] for line in t.splitlines() if not line.startswith('#') and line][:7]);print([line[:85] for line in t.splitlines() if 'ERROR' in line or '#Table' in line])
