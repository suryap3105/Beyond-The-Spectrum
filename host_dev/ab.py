from base import *
AB='869611799d4a41a294a414a113ef33c6fe9db34c'
HASH='ef2eaad7fb8555123522c953c55cd3b4805bd130295b69cde23682085ed0f86b'
def before(*files):
    conf=check('ab.py', *files)
    for name in ('AB_CONFIG.json','AB_PREREGISTRATION.md'):tracked(D/name,AB)
    pinned(D/'AB_CONFIG.json',HASH)
    verify(D/'prefix')
    a=pd.read_parquet(D/'prefix/events.parquet')
    allowed(a)
    assert (a.stage.eq('development')==a.idx.lt(924)).all()
    return a,conf['archive']
def finish(folder,**kw):
    save(folder/'receipt.json',dict(registration=AB,config=HASH,commit=git('rev-parse','HEAD').decode().strip(),
      files={p.name:digest(p) for p in sorted(folder.iterdir()) if p.is_file()},**kw))
def confirmed(name):
    folder=D/name
    tracked(folder/'receipt.json')
    m=read(folder/'receipt.json')
    assert m['registration']==AB and m['config']==HASH
    for n,h in m['files'].items():pinned(folder/n,h)
    return m
def families(a):
    verify(D/'audit')
    y=pd.read_csv(D/'audit/class_ledger.csv')
    assert y.parent.equals(a.parent) and y.idx.equals(a.idx)
    return y.family.map({'other_Ia':0,'Ibc':1,'IIb':2,'peculiar_Ia':3,'other_II':4}).astype(int)
def wil(x,n):
    if not n:return (np.nan,)*3
    z=1.95996398454
    p=x/n
    u=(p+z*z/(2*n))/(1+z*z/n)
    w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return p,max(0,u-w),min(1,u+w)
def rate(name,x,n):
    return dict(zip([name,name+'_lo',name+'_hi'],wil(x,n)))
