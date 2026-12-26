"""Additional dated entries missed by the first public catalogues. Do not requery excluded parents."""
from lookup_b import *
import lookup_b as L,log_b
def build():
    q=log_b.logs()
    q=q[q.groupby('parent').log_type.transform('nunique')==1].drop_duplicates('parent').set_index('parent')
    q.log_type=q.log_type.map(norm)
    q=q[q.log_type.map(family).isin(B.CL)]
    rows=[]
    for f in sorted(S.glob('loc*.gz')):
        data=gzip.decompress(f.read_bytes()).decode('latin1')
        for tr in re.findall(r'<tr>(.*?)</tr>',data,flags=re.S|re.I):
            if 'Type' not in tr and not re.search(r'>I[aIbcnP/-]',tr):continue
            cells=[re.sub('<[^>]*>','',t).strip() for t in re.findall('<td[^>]*>(.*?)</td>',tr,flags=re.S|re.I)]
            if len(cells)!=11:continue
            ra,de,_,_,date,_,_,typ,mag,name,aliases=cells
            name=re.sub('^(SN|AT) *','',name).lower()
            if name in q.index and q.at[name,'log_type']==norm('SN '+typ) and date[:10]<'2024/10/01':
                rows.append([name,ra,de,date,norm('SN '+typ),mag,aliases])
    x=pd.DataFrame(rows,columns=['parent','ra','dec','date','loc_type','reported_mag','alias_list'])
    x=x[~x.parent.duplicated(False)].copy()
    def angle(text):
        try:
            u,v,w=map(float,text.lstrip('+-').split(':'))
            if 0<=w<=60 and 0<=v<60:return (u+v/60+w/3600)*(-1 if text.startswith('-') else 1)
        except ValueError:pass
        return np.nan
    x.ra=x.ra.map(angle)*15;x.dec=x.dec.map(angle)
    x['discovery']=day(pd.to_datetime(x.date.str[:10],format='%Y/%m/%d',errors='coerce'))+pd.to_numeric('0.'+x.date.str[11:],errors='coerce').fillna(0)
    x=x[x.dec.between(-32,90)&x.ra.between(0,360)&x.discovery.between(58119,60584)].copy()
    x=x.set_index('parent',drop=False);x.index.name='candidate'
    z=df(R/'census.csv.gz')
    x=x[~x.index.isin(z.index[z.block|z.evidence_conflict|z['query']|z.spec_id.notna()|z.objid.notna()])]
    x['type']=x.loc_type;x['truth']=x.type.map(family)
    x['cohort']='dated_extension';x['random']=x.index.map(digest)
    names=x.alias_list.str.findall(ZTF).apply(lambda a:sorted(set(a)))
    x['hint']=names.map(lambda a:a[0] if len(a)==1 else '')
    x['multi_id']=names.str.len()>1
    x['draw']=False;x['dated']=False;x['evidence_conflict']=False
    x['decision']='extension'
    x=screen(x)
    old=df(R/'search.csv')
    v=df(R/'counterparts.csv');v['aliases']=v.index
    x['first_hit']=B.veto(x,old)|B.veto(x,v)|x.hint.isin(v.index)
    x['keep']=~x.first_hit&~x.block
    x.to_csv(R/'additional_screen.csv')
    y=x[x.keep].sort_index()
    print('Additional dated search',len(y),y.truth.value_counts().to_dict(),flush=True)
    return y
def fetch(live):
    L.R=R/'more';L.R.mkdir(exist_ok=True)
    F.S=S/'more'
    x=build()
    x.to_csv(L.R/'search.csv')
    if len(x):
        z=L.prepare(live)
        prior=df(R/'counterparts.csv')
        assert not set(z.index)&set(prior.index)
        L.retrieve(z,live)
if __name__=='__main__':fetch('live' in sys.argv)
