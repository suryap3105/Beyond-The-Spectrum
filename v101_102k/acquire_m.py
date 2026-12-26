from base_m import *
from urllib.parse import quote
def clean(x):return re.sub('[^a-z0-9]','',x.lower().strip().removeprefix('sn'))
def index():
    q=viz('asiago').apply(lambda s:s.str.strip() if s.dtype==object else s)
    q=q[q.Type.isin(['Ib','Ic'])].copy();assert len(q)==336
    print(q[['RAJ2000','DEJ2000']].isna().sum(),flush=True)
    complete=q.RAJ2000.fillna('').str.contains(' ')&q.DEJ2000.fillna('').str.contains(' ')
    table(q[~complete],'unlocated');q=q[complete].copy()
    p=SkyCoord(q.RAJ2000.to_list(),q.DEJ2000.to_list(),unit=('hourangle','deg'))
    a=pd.DataFrame(dict(parent=q.SN.map(clean),alias_list='SN'+q.SN,ra=p.ra.deg,dec=p.dec.deg,reg_type='SN '+q.Type,source='Asiago',confirmed=q.u_SN.eq(''),date=q.EpMax))
    t=tns(S/'tns26.gz')
    t=t[t.type.isin(['SN Ib','SN Ic'])].drop_duplicates('parent')
    a=pd.concat([a,pd.DataFrame(dict(parent=t.parent,alias_list=t.aliases.fillna(''),ra=t.ra,dec=t.dec,reg_type=t.type,source='TNS26',confirmed=True,date=t.discoverydate.str[:10]))])
    a=a.set_index('parent',drop=False);a['hint']=a.alias_list.str.extract('(ZTF[0-9]{2}[a-z]{7})',expand=False).fillna('');a['multi_id']=False
    assert a.index.is_unique
    a['prior']=exclude(a);a['peer']=cKDTree(sky(a)).query(sky(a),2)[0][:,1]*206265<3
    a['v11']=False
    refs={}
    for era in ['1990-1999','2000-2004','2005-2009','2010-2014','2015-2019']:
        tree=json.loads(raw('sne-'+era) if era<'2010' else gzip.decompress((I/'sources'/('tree_sne-'+era+'.gz')).read_bytes()))
        assert not tree['truncated']
        for v in tree['tree']:
            if re.fullmatch('SN[12][0-9]{3}[A-Za-z]+.json',v['path']):
                refs.setdefault(clean(v['path'][:-5]),[]).append((era,tree['sha'],v))
    a['paths']=[len(refs.get(k,[])) for k in a.index];a['query']=a.confirmed&~a.prior&~a.peer&(a.paths==1)
    print(a.groupby(['source','reg_type'])[['prior','paths','query']].agg(['sum','size']),flush=True)
    print('new2026',a[(a.source=='TNS26')&~a.prior].index.tolist())
    table(a,'registry');return a,refs
def run(live):
    lock();a,refs=index()
    def get(k):
        era,sha0,v=refs[k][0]
        url='https://raw.githubusercontent.com/astrocatalogs/sne-'+era+'/'+sha0+'/'+quote(v['path'])
        try:
            b=fetch('obj_'+k,url,live=live)
            assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()==v['sha']
            obj=next(iter(json.loads(b).values()))
            types='|'.join(str(z['value']) for z in obj.get('claimedtype',[]))
            labels='|'.join(str(z['value']) for z in obj.get('alias',[]))
            return dict(parent=k,types=types,aliases=labels,spectra=len(obj.get('spectra',[])),phot=len(obj.get('photometry',[])),url=url,ok=True)
        except Exception as e:
            print(k,str(e)[:100],flush=True);return dict(parent=k,url=url,ok=False)
    with ThreadPoolExecutor(4) as w:
        rows=list(w.map(get,a.index[a['query']]))
    if rows:
        t=table(rows,'retrieved')
        print(t[['ok','spectra','phot']].sum(),flush=True)
if __name__=='__main__':run('live' in sys.argv)
