from fetch_e import *
import common_d as C
from common_d import U,G,V,B,K,H,L,F,cKDTree,df,family,ZTF,norm,joblib,Q
F.S=S/'tap';F.S.mkdir(exist_ok=True)
START=61041; END=61375; TRAIN_END=61284
def output(t,name):t.to_csv(R/(name+'.csv'))
def read(name):return df(R/(name+'.csv'))
def dig(key,p):return hashlib.sha256(('E1|'+key+'|'+p).encode()).hexdigest()
def role(p):
    j=int(dig('role',p)[:8],16)%10
    return ('train' if j<5 else 'cal' if j<7 else 'cut' if j==7 else 'test')
def screen(t):
    v=C.prior(t)
    old=pd.read_csv(D/'results/exclusions.csv.gz')
    names=set()
    for a in old.aliases.dropna(): names.update(B.aliases(a))
    v['prior_D']=B.veto(v,old)|[bool(names&B.aliases(a,b,k)) for k,a,b in zip(v.index,v.alias_list,v.parent)]
    return v.prior|v.prior_D
def lock(key,fs):
    p=R/(key+'.json')
    data={v.relative_to(ROOT).as_posix():A.sha(v) for v in fs}
    if p.exists():assert json.loads(p.read_text())==data
    else:p.write_text(json.dumps(data,indent=2))
def check(key):
    for f,h in json.loads((R/(key+'.json')).read_text()).items():assert A.sha(ROOT/f)==h,f
