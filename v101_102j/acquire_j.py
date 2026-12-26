from base_j import *
import re
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree
def tns(p):
    a=pd.DataFrame(json.loads(gzip.decompress(p.read_bytes()))).rename(columns=lambda c:c[2:])
    a['parent']=a.fullname.str.replace('SN ','',regex=False).str.lower()
    a['dec']=pd.to_numeric(a.declination,errors='coerce');a['ra']=pd.to_numeric(a.ra,errors='coerce')
    a['z']=pd.to_numeric(a.redshift,errors='coerce')
    a['discovery']=pd.to_datetime(a.discoverydate,errors='coerce',format='mixed').apply(lambda x:x.to_julian_date()-2400000.5 if pd.notna(x) else np.nan)
    a['aliases']=a.groupby('parent').internalname.transform(lambda x:'|'.join(sorted(set(x.dropna()))))
    return a
def sky(q):
    a,b=np.radians(q[['ra','dec']].to_numpy()).T
    return np.c_[np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)]
def registry():
    a=pd.concat([tns(p) for p in sorted((R/'v101_102c/sources/catalogues').glob('SN*.gz'))])
    t=a.drop_duplicates('parent').set_index('parent')
    h,y,sp,_=load()
    z=t.reindex(h.parent);z.index=h.index
    dist=np.linalg.norm(sky(z)-sky(h),axis=1)*206265
    z['z']=z.z.where((dist<3)&z.z.between(.001,.25))
    table(z[['z','type','discovery']].assign(oid=h.index,sep=dist,matched=z.type==h.subtype),'redshift')
    g=tns(I/'sources/sn2026.gz').drop_duplicates('parent').set_index('parent')
    d=csv('released_spec').set_index('oid')
    q=a[a.internalname.isin(d.index)].drop_duplicates('internalname').set_index('internalname').reindex(d.index)
    q['reg_type']=d.subtype;q['source']='Uzsoy';q['consistent']=q.type==q.reg_type
    b=pd.read_csv(I/'sources/bts2026.gz').set_index('ZTFID')
    b=b[b.type.isin(['SN Ib','SN Ic','SN Ia','SN II'])].copy()
    b['parent']=b.IAUID.str.replace('SN','',regex=False).str.lower()
    b['reg_type']=b.type;b['source']='BTS2026'
    pos=SkyCoord(b.RA,b.Dec,unit=('hourangle','deg'))
    b['ra']=pos.ra.deg;b['dec']=pos.dec.deg
    e=g.reindex(b.parent);e.index=b.index
    b['consistent']=(e.type==b.type)&(np.linalg.norm(sky(e)-sky(b),axis=1)*206265<=3)
    b['aliases']=e.aliases;b['z']=e.z;b['discovery']=e.discovery
    q=pd.concat([q,b],axis=0);q.index.name='oid'
    q=q[['parent','reg_type','ra','dec','source','aliases','consistent','z','discovery']].copy()
    q['hint']=q.index;q['alias_list']=q.aliases.fillna('')+'|'+q.hint
    q['multi_id']=q.parent.duplicated(False)|q.index.duplicated(False)|(q.alias_list.str.findall('ZTF[0-9]{2}[a-z]{7}').apply(lambda x:len(set(x)))>1)
    known=q.ra.notna()&q.dec.notna()&~q.index.duplicated(False)
    w=q[known].copy()
    old=pd.read_csv(PRE/'exclusions.csv.gz')
    w['prior']=veto(w)|B.veto(w,old)|B.veto(w.assign(parent=w.alias_list+'|'+w.parent),old)
    w['close']=cKDTree(sky(w)).query(sky(w),k=2)[0][:,1]*206265<3
    q['prior']=True;q['close']=True
    q.loc[known,['prior','close']]=w[['prior','close']].to_numpy()
    q['identified']=known;q['eligible']=known&q.consistent&~q.prior&~q.close&~q.multi_id&q.discovery.lt(STOP-90)
    q['V11_eligible']=False
    table(q.reset_index(),'registry')
    w=q[known].copy()
    w['stage']='J_search';w['aliases']=w.alias_list
    w[['ra','dec','aliases','parent','stage','V11_eligible']].to_csv(D/'exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print(q.groupby(['source','reg_type'])[['identified','prior','consistent','eligible']].agg({'identified':['size','sum'],'prior':'sum','consistent':'sum','eligible':'sum'}),flush=True)
    return q
def collect(q,live):
    w=q[q.eligible].copy()
    w=w.assign(delta=(w.z-.05).abs()).sort_values('delta',kind='stable')
    w=pd.concat([w[w.reg_type.isin(['SN Ib','SN Ic'])],w[w.reg_type.isin(['SN Ia','SN II'])].groupby('reg_type').head(24)])
    print('Candidates',len(w),flush=True)
    if not len(w):return
    E.F.S=S/'tap';E.F.S.mkdir(exist_ok=True)
    def query(ids,t,cols,tail=''):
        parts=[]
        for n in range(0,len(ids),48):
            sub=sorted(ids)[n:n+48];assert all(re.fullmatch('ZTF[0-9]{2}[a-z]{7}',o) for o in sub)
            a=E.F.csv('SELECT '+cols+' FROM ztf.'+t+' WHERE oid IN ('+','.join("'"+o+"'" for o in sub)+')'+tail,t+str(n),live)
            assert set(a.oid)<=set(sub);parts.append(a)
        return pd.concat(parts)
    obj=query(w.index,'object','oid,meanra,meandec,firstmjd').set_index('oid').reindex(w.index)
    w['ref_ra']=w.ra;w['ref_dec']=w.dec
    w.ra=obj.meanra;w.dec=obj.meandec
    w['sep']=np.linalg.norm(sky(w)-sky(q.loc[w.index]),axis=1)*206265
    table(w.reset_index(),'requested')
    w=w[w.sep<=3];print('Position',len(w),flush=True)
    if not len(w):return
    frames={t:query(w.index,t,E.F.COLS[t],' AND fid IN (1,2) AND mjd < 61391') for t in ['forced_photometry','detection']}
    trig,d,f=E.V.catalogue(w,frames)
    output=[];log=[]
    for o,t in w.iterrows():
        tr=trig.get(o,np.nan);a=E.V.matrix(d[d.oid==o]);p=f[f.oid==o]
        u=E.V.unique(a,E.V.matrix(p));v=E.V.merge(a,u)
        for point in v:
            direct=np.any(np.all(point==a,axis=1))
            proxy=point[0] if direct else p[(p.mjd==point[0])&(p.band==point[1])].packet.iloc[0]
            assert point[0]-2/86400<=proxy<=tr+90
            output.append(dict(oid=o,parent=t.parent,mjd=point[0],band=int(point[1]),flux=point[2],err=point[3],direct=direct,packet_proxy=proxy,receipt=np.nan))
        def pairs(b):
            c=V.pairs(b,0.);s=c[c[:,2]<=.25,0];gap=s[:,None]-s
            return len(s),bool(((gap>=3)&(gap<=5)).any())
        n,r=pairs(v);nd,rd=pairs(a)
        good=v[v[:,2]>=3*v[:,3]];g=sum(good[:,1]==0);rr=len(good)-g
        ready=abs(tr-t.discovery)<=60 and tr+90<STOP and min(g,rr)>=5
        log.append(dict(oid=o,parent=t.parent,reg_type=t.reg_type,z=t.z,trigger=tr,direct=len(a),forced=len(u),g=g,r=rr,pairs_before=nd,pairs_after=n,repeat_before=rd,repeat_after=r,quality=ready,admitted=False))
    table(output,'measurements')
    print(table(log,'recovered').groupby('reg_type')[['direct','forced','quality','repeat_before','repeat_after']].sum())
if __name__=='__main__':
    lock();collect(registry(),'live' in sys.argv)
