"""Receipt-ordered observing advisory only. No instrument API and no automatic enrollment."""
from base_e import *
import os,secrets,math
def require(ok,message):
    if not ok: raise ValueError(message)
def stamp():return dt.datetime.now(dt.timezone.utc).timestamp()/86400+40587
def finite(*values):return all(type(x) in [int,float] and math.isfinite(x) for x in values)
def choice(arm,trigger,anchor,observed,when,n):
    if when-trigger>90:return 'expired'
    if n>=6:return 'complete'
    if arm=='guard' and anchor is not None and when-anchor<5 and B.usable(np.array(observed)):return 'gap'
    return 'take'
def receive(obs,anchor,point):
    obs.append(point);obs.sort(key=lambda z:z[0])
    if anchor is None and point[0]-obs[0][0]<=30:
        p=V.pairs(np.asarray([a for a in obs if a[0]-obs[0][0]<=30],float),0.)
        p=p[p[:,2]<=.25]
        if len(p):return obs[0][0]+p[0,0]
    return anchor
def disjoint(e,state):
    oid=e['object_id'];p=e['parent']
    require(bool(re.fullmatch(ZTF,oid)) and bool(re.fullmatch('[A-Za-z0-9_-]+',p)),'invalid IDs')
    require(finite(e['ra'],e['dec']) and 0<=e['ra']<360 and -90<=e['dec']<=90,'bad position')
    require(isinstance(e['aliases'],str),'aliases')
    alias=e['aliases']+'|'+oid+'|'+p
    require(set(re.findall(ZTF,alias))=={oid},'ambiguous ZTF identity')
    v=pd.DataFrame([dict(parent=p,ra=e['ra'],dec=e['dec'],alias_list=alias,hint=oid,multi_id=False)],index=[oid])
    require(not screen(v).any(),'prior or protected')
    prev=pd.read_csv(R/'exclusions.csv.gz')
    if state:prev=pd.concat([prev,pd.DataFrame([a['identity'] for a in state.values()])],ignore_index=True)
    require(not B.veto(v.assign(parent=alias),prev).any(),'duplicate or reserved')
    return dict(ra=e['ra'],dec=e['dec'],aliases=alias)
FIELDS={
 'trigger':'parent aliases ra dec field band obs flux error depth broker_mjd packet_id',
 'offer':'visit field band planned seconds overhead_cap',
 'attempt':'visit start seconds overhead weather result',
 'packet':'visit obs flux error depth broker_mjd processed_mjd packet_id source'}
def advance(state,e,now,cfg,assigned=None):
    k=e['kind'];oid=e['object_id']
    require(k in FIELDS and set(e)==set(FIELDS[k].split())|{'kind','object_id'},'unexpected fields')
    require(finite(now) and now>=cfg['start_mjd'],'clock')
    if k=='trigger':
        require(oid not in state and assigned in ('guard','ordinary') and now<cfg['close_mjd'],'enrollment')
        require(finite(e['obs'],e['broker_mjd'],e['flux'],e['error'],e['depth']) and cfg['start_mjd']<=e['obs']<=e['broker_mjd']<=now,'timing')
        require(e['band'] in (0,1) and e['error']>0 and e['flux']>=3*e['error'] and e['field'] and e['packet_id'],'bad trigger')
        ident=disjoint(e,state)
        state[oid]=dict(identity=ident,arm=assigned,t=e['obs'],visits={},obs=[[e['obs'],e['band'],e['flux'],e['error']]],anchor=None,
            spent=0.,overhead=0.,pending=None,attempts=0,packets=[e['packet_id']],last=e['obs'],V11_eligible=False)
        return assigned
    require(oid in state,'unenrolled')
    a=state[oid];v=e['visit'];require(isinstance(v,str) and v,'visit id')
    if k=='offer':
        when=e['planned'];sec=e['seconds'];oh=e['overhead_cap']
        require(finite(when,sec,oh) and when>=now and when>a['last'] and 0<sec<=180 and oh>=0,'bad opportunity')
        require(v not in a['visits'] and a['pending'] is None and e['band'] in (0,1) and e['field'],'offer sequence')
        pick=choice(a['arm'],a['t'],a['anchor'],a['obs'],when,a['attempts'])
        if pick=='take' and (a['spent']+sec>180 or a['overhead']+oh>cfg['overhead_s']):pick='budget'
        a['visits'][v]=dict(offer=e,choice=pick)
        if pick=='take':a['pending']=v
        a['last']=when
        return pick
    require(v in a['visits'] and a['visits'][v]['choice']=='take','skipped or unrequested')
    w=a['visits'][v];o=w['offer']
    if k=='attempt':
        require(a['pending']==v and 'attempt' not in w and e['result'] in ('failed','weather','observed','limit'),'attempt state')
        require(finite(e['start'],e['seconds'],e['overhead']) and o['planned']<=e['start']<=now and e['seconds']>=0 and e['overhead']>=0,'attempt clock')
        require(e['start']+e['seconds']/86400<=now and e['weather'] and (e['seconds']>0 or e['result'] in ('weather','failed')),'missing cost')
        a['attempts']+=1;a['pending']=None;a['spent']+=e['seconds'];a['overhead']+=e['overhead'];w['attempt']=e
        a['last']=e['start']
        if e['seconds']>o['seconds'] or e['overhead']>o['overhead_cap'] or e['start']-a['t']>90:
            a['violation']=True;return 'budget_or_time_violation'
        return 'charged'
    require('attempt' in w and w['attempt']['result'] in ('limit','observed') and 'packet' not in w,'unavailable exposure')
    start=w['attempt']['start'];source=e['source']
    require(e['packet_id'] and e['packet_id'] not in a['packets'] and source in ('direct','forced','limit'),'packet')
    require(finite(e['obs'],e['depth'],e['processed_mjd'],e['broker_mjd']) and start<=e['obs']<=start+w['attempt']['seconds']/86400+2/86400,'exposure mismatch')
    require(e['obs']<=e['processed_mjd']<=e['broker_mjd']<=now,'future evidence')
    if source!='limit':require(finite(e['flux'],e['error']) and e['error']>0,'flux')
    else:require(e['flux'] is None and e['error'] is None,'limit with flux')
    require((source=='limit')==(w['attempt']['result']=='limit'),'type mismatch')
    if source=='direct' and e['obs']-a['t']<=90:
        a['anchor']=receive(a['obs'],a['anchor'],[e['obs'],o['band'],e['flux'],e['error']])
    w['packet']=e;a['packets'].append(e['packet_id'])
    return 'delivered'
def checksum(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def process(folder,config,line):
    cfg=json.loads(config.read_text())
    require(cfg.get('development_only') is True and cfg.get('observing_authority') and cfg.get('registration') and cfg.get('v11_separation')
        and cfg.get('review_protocol') and cfg.get('feed') and cfg.get('approved') is True,'no documented development access or separation')
    require(finite(cfg['start_mjd'],cfg['close_mjd'],cfg['overhead_s']) and cfg['start_mjd']<cfg['close_mjd'] and cfg['overhead_s']>0,'registration')
    require(cfg.get('study_sha256')==A.sha(P/'reproduction.json'),'wrong freeze')
    require(P not in folder.resolve().parents and folder.resolve()!=P and ROOT in folder.resolve().parents,'separate local journal required')
    folder.mkdir(exist_ok=True)
    state={};prev=checksum(cfg);last=0
    logs=sorted(folder.glob('*.json'))
    for i,f in enumerate(logs):
        item=json.loads(f.read_text())
        require(f.name==f'{i:08}.json' and item['previous']==prev and last<=item['receipt'] and item['hash']==checksum({k:v for k,v in item.items() if k!='hash'}),'journal mismatch')
        prev=item['hash'];last=item['receipt']
        require(advance(state,item['event'],last,cfg,item['allocation'])==item['action'],'cannot reproduce choice')
    now=stamp();e=json.loads(line)
    require(now>=last and not (e.get('kind')=='offer' and state.get(e.get('object_id'),{}).get('violation')),'clock or overrun')
    arm=secrets.choice(['ordinary','guard']) if e['kind']=='trigger' else None
    action=advance(state,e,now,cfg,arm)
    require(e['kind']!='offer' or e['planned']>=stamp(),'decision missed opportunity')
    record=dict(previous=prev,receipt=now,allocation=arm,event=e,action=action,decision_time=stamp())
    record['hash']=checksum(record)
    with (folder/f'{len(logs):08}.json').open('x') as out:json.dump(record,out,allow_nan=False)
    return dict(action=action,hash=record['hash'])
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Use prospective_e.py registration.json local-journal-directory with one JSON event per line')
    for line in sys.stdin:print(json.dumps(process(Path(sys.argv[2]),Path(sys.argv[1]),line)),flush=True)
