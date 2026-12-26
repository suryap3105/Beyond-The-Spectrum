from ab import *
HREG='08df5712d507eca8808393691b5bb1ffc5429a9e'
HH='e2e44b9a3102db1f40fed19549c4d93115a7f9fd03f694e41a7cde65731183ab'
def setup(*deps):
    a,h=before('host.py',*deps)
    for f in ['H1_RETROSPECTIVE.md','H1_CONFIG.json']:tracked(D/f,HREG)
    pinned(D/'H1_CONFIG.json',HH)
    confirmed('b_prelabel')
    assert all(confirmed('b_results')['flags'])
    return a,h
def complete(folder,**kw):
    finish(folder,host_reg=HREG,host_sha=HH,**kw)
def checked(folder):
    r=confirmed(folder)
    assert r['host_reg']==HREG and r['host_sha']==HH
    return r
