"""Training-only supplement on the next completed northern ZTF discovery dates."""
from acquire_h import *
import gzip
from html import unescape
from discover_h import lock
STOP=61391
def veto(v):
    flag=E.screen(v).to_numpy()
    for old in [pd.read_csv(R/'v101_102e/results/exclusions.csv.gz'),csv('exclusions')]:
        flag|=B.veto(v,old)|B.veto(v.assign(parent=v.alias_list+'|'+v.parent),old)
    return flag
def records():
    h=pd.DataFrame(json.loads(gzip.decompress((E.S/'sn2026.gz').read_bytes()))).rename(columns=lambda c:c[2:])
    h=h[h.discoverydate.str[:10].between('2026-09-01','2026-09-16')].copy()
    h['parent']=h.fullname.str.replace('^SN ','',regex=True).str.lower()
    h['dec']=pd.to_numeric(h.declination);h['ra']=pd.to_numeric(h.ra)
    text=unescape(re.sub('<[^>]*>','',gzip.decompress((E.S/'log2026.gz').read_bytes()).decode('latin1')))
    a=re.split(r'\b(2026/\d\d/\d\d)\b',re.sub(r'\s+',' ',text))
    log=defaultdict(list)
    for stamp,body in zip(a[1::2],a[2::2]):
        if stamp>'2026/12/16':continue
        for p,t in re.findall(r'\b(?:SN|AT)?(2026[a-z]+)\s*\(Type ([A-Za-z0-9/ -]+)\)',body):
            log[p].append((stamp,'SN '+t.strip()))
    rows=[]
    for name,f in h.groupby('parent'):
        r=f.iloc[0];types=set(f.type)
        if not types&{'SN Ic','SN Ib','SN Ic-BL','SN Ib/c'}:continue
        alias='|'.join(sorted(set(f.internalname.fillna(''))-{''}))
        hints=set(re.findall(E.ZTF,alias))
        dupe=f.discoverydate.nunique()!=1 or len(types)>1 or max(np.linalg.norm(B.sky(f)-B.sky(f)[0],axis=1)*206264.806)>3
        reports=[(d,t) for d,t in log[name] if d.replace('/','-')>=r.discoverydate[:10]]
        rows.append(dict(parent=name,ra=r.ra,dec=r.dec,discovery=(pd.Timestamp(r.discoverydate)-pd.Timestamp('1858-11-17')).total_seconds()/86400,
            reg_type=r.type,alias_list=alias,hint=sorted(hints)[0] if hints else '',multi_id=len(hints)>1,dispute=dupe,report=str(reports),
            concordant=bool(reports) and {v for d,v in reports}==types,role='training_candidate',V11_eligible=False))
    q=pd.DataFrame(rows).set_index('parent',drop=False)
    q['prior']=veto(q);q['eligible']=~q.prior&~q.multi_id&~q.dispute&q.dec.between(-32,90)&~(q.hint.ne('')&q.hint.duplicated(False))
    table(q,'supplement_frame');print(q[['reg_type','concordant','eligible','prior']],flush=True)
    return q
def run(live):
    lock();assert sha(D/'extension.json')==(D/'extension.sha256').read_text().strip()
    E.F.S=S/'tap';E.F.S.mkdir(exist_ok=True)
    q=records();q=q[q.eligible].copy()
    if not len(q):return
    predicate="1=CONTAINS(POINT('ICRS',meanra,meandec),CIRCLE('ICRS',{:.8f},{:.8f},0.000834))"
    query="SELECT oid,meanra,meandec,firstmjd FROM ztf.object WHERE firstmjd < 61391 AND ("+' OR '.join(predicate.format(r.ra,r.dec) for r in q.itertuples())+")"
    obj=E.F.csv(query,'cone',live).rename(columns={'meanra':'ra','meandec':'dec'}).set_index('oid')
    assert obj.index.is_unique
    q['oid']='';q['match']='missing'
    for name,row in q.iterrows():
        g=obj[np.linalg.norm(B.sky(obj)-B.sky(q.loc[[name]])[0],axis=1)*206264.806<=3]
        if len(g)==1:
            o=g.index[0];q.at[name,'oid']=o
            q.at[name,'match']='matched' if (not row.hint or row.hint==o) and re.fullmatch(E.ZTF,o) else 'conflict'
        if len(g)>1:q.at[name,'match']='ambiguous'
    q.loc[q.oid.ne('')&q.oid.duplicated(False),'match']='shared'
    print(q[['oid','match']],flush=True);table(q,'supplement_matches')
    x=q[q.match=='matched'].set_index('oid').copy()
    if x.empty:return
    x['ref_ra']=x.ra;x['ref_dec']=x.dec;x['ra']=obj.ra;x['dec']=obj.dec
    x['prior']=veto(x);t=x[~x.prior]
    assert t.index.is_unique
    if not len(t):return
    qry="SELECT "+E.F.COLS['detection']+" FROM ztf.detection WHERE oid IN ("+','.join("'"+k+"'" for k in sorted(t.index))+") AND fid IN (1,2) AND mjd < 61391"
    rows=E.F.csv(qry,'detections',live);assert set(rows.oid)<=set(t.index)
    raw=E.V.format_flux(rows[E.V.good_position(rows,t)],False)
    triggers=raw[raw.flux>=3*raw.err].groupby('oid').mjd.min();raw=E.V.between(raw,triggers)
    curves={};info=[]
    for oid,r in x.iterrows():
        a=E.V.matrix(raw[raw.oid==oid]);a,g,b,n,span=prepare_z(a);when=triggers.get(oid,np.nan)
        status='train'
        if r.prior:status='prior_exclusion'
        elif not r.concordant:status='no_concordant_log'
        elif not len(a):status='missing_trigger'
        elif not 61041<=when<STOP-90 or abs(when-r.discovery)>60:status='timing_hold'
        elif not B.usable(a) or min(g,b)<1:status='insufficient'
        elif min(g,b)<3 or n<5 or span<10:status='sparse_train'
        if status in ['train','sparse_train']:curves[oid]=a
        info.append(dict(id=oid,**r.to_dict(),trigger=when,g=g,r=b,nights=n,span=span,status=status))
    np.savez_compressed(D/'supplement.npz',**curves)
    print(table(info,'supplement')[['id','parent','g','r','nights','status']].to_string(index=False),flush=True)
def prepare_z(a):
    d=a[a[:,2]>=3*a[:,3]]
    g,r=[len(set(np.floor(d[d[:,1]==i,0]))) for i in [0,1]]
    return a,g,r,len(set(np.floor(d[:,0]))),np.ptp(d[:,0]) if len(d) else 0.
if __name__=='__main__':run('live' in sys.argv)
