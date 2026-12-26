"""Shared identity screen and sealed upstream replay code."""
from archive_d import *
sys.path.insert(0,str(C))
import registry_c as Z,schedule_c as Q,streams_c as CS,joblib
from registry_c import B,F,K,U,V,G,L,H,family,norm,ZTF,cKDTree
F.S=S/'tap'
POLS=['conditional','bridge']
MODES=['ordinary','guard','full','ordinary_direct','guard_direct','ordinary180','guard180']
def digest(label,k):return hashlib.sha256(('Drep|'+label+'|'+k).encode()).hexdigest()
def dload(k):return df(R/(k+'.csv'))
def save(q,k):q.to_csv(R/(k+'.csv'))
def lock(name,files):
    p=R/(name+'.json')
    a={f.relative_to(ROOT).as_posix():sha(f) for f in sorted(files)}
    if p.exists():
        if a!=json.loads(p.read_text()):raise ValueError('Changed inputs '+name)
    else:p.write_text(json.dumps(a,indent=2))
def check(name):
    for k,h in json.loads((R/(name+'.json')).read_text()).items():
        if sha(ROOT/k)!=h:raise ValueError(k)
def registry():
    rows=[]
    for path in sorted((S/'registry').glob('*.gz')):
        for row in json.loads(gzip.decompress(path.read_bytes())):
            parent=re.sub(r'^(?:SN|AT) +','',row['d:fullname']).lower()
            if re.fullmatch('2025[a-z]+',parent):rows.append((parent,row))
    return rows
def prior(x):
    x=x.copy();x['truth']='';x['multi_id']=x.multi_id.astype(bool)
    z=H.screen(x)
    veto=pd.concat([pd.read_csv(OLD/'screen_exclusions.csv.gz'),pd.read_csv(C/'results/exclusions.csv.gz')],ignore_index=True)
    names=set()
    for s in veto.aliases:names.update(B.aliases(s))
    z['prior_BC']=B.veto(z,veto)|[bool(names.intersection(B.aliases(str(r.alias_list),r.parent,k))) for k,r in z.iterrows()]
    z['other_roster']=False
    for fn in ['v101/results/broker_screen.csv','v101/sources/intake.csv','v101_102r/sources/frame.csv','v101/sources/bts_screen.csv']:
        j=df(ROOT/fn);z['other_roster']|=z.parent.isin(j.parent)|z.hint.isin(j.index)|z.index.isin(j.index)
    z['prior']=z.block|z.prior_BC|z.other_roster
    return z
