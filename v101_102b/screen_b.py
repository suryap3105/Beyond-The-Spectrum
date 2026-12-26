"""Historical public catalogue frame and identity-only checks, before broker linkage."""
from archive_b import *
sys.path.insert(0,str(A))
import fetch_a as F,identify_a as I
from identify_a import B,K,U,df,day,family,cKDTree
F.S=S/'tap'
ZTF=r'ZTF[12][0-9][a-z]{7}'
def digest(t):return int(hashlib.sha256(('B2024|'+t).encode()).hexdigest()[:12],16)
def norm(t):
    s=str(t).strip()
    return B.CONTROL.get(s,s)
def ref24():
    data=gzip.decompress((S/'loc2024.gz').read_bytes()).decode('latin1')
    lines=[]
    for tr in re.findall('<tr>(.*?)</tr>',data,flags=re.S|re.I):
        cells=[re.sub('<[^>]*>','',t).strip() for t in re.findall('<td[^>]*>(.*?)</td>',tr,flags=re.S|re.I)]
        if len(cells)!=11:continue
        ra,de,_,_,date,_,_,typ,mag,name,aliases=cells
        name=re.sub('^(SN|AT) *','',name).lower()
        if re.fullmatch(r'2024[a-z]+',name) and date[:10]<'2024/10/01' and date.startswith('2024/'):
            lines.append([name,ra,de,date,typ,mag,aliases])
    q=pd.DataFrame(lines,columns=['parent','ra','dec','date','loc_type','reported_mag','alias_list'])
    q=q[q.ra.str.match(r'\d+:\d+:\d+')&q.dec.str.match(r'[+-]?\d+:\d+:\d+')].copy()
    def angle(text):
        u,v,w=map(float,text.lstrip('+-').split(':'))
        assert 0<=w<=60 and 0<=v<60
        return (u+v/60+w/3600)*(-1 if text.startswith('-') else 1)
    q.ra=q.ra.map(angle)*15;q.dec=q.dec.map(angle)
    q['discovery']=day(pd.to_datetime(q.date.str[:10],format='%Y/%m/%d',errors='coerce'))+pd.to_numeric('0.'+q.date.str[11:],errors='coerce').fillna(0)
    q['loc_type']=('SN '+q.loc_type).map(norm)
    q['cohort']='2024_census'
    return q[~q.parent.duplicated(False)].set_index('parent')
def make():
    t=pd.read_csv(S/'early.gz',low_memory=False).rename(columns={'name':'parent','declination':'dec','internal_names':'alias_list','type':'tns_type'})
    t['discovery']=day(t.discoverydate);t['tns_modified']=day(t.lastmodified)
    t.tns_type=t.tns_type.map(norm)
    t=t[t.parent.str.fullmatch('20(18|19|2[0-3])[a-z]+',na=False)&~t.parent.duplicated(False)].set_index('parent')
    t['cohort']='2023_snapshot'
    t=t[['ra','dec','alias_list','cohort','tns_type','objid','discovery','tns_modified']]
    r=ref24()
    c=pd.concat([t,r])
    w=pd.read_csv(S/'spectra.gz',low_memory=False,skipinitialspace=True)
    w['parent']=w['IAU name'].str.replace('^(SN|AT) *','',regex=True).str.lower()
    w['observed']=pd.to_numeric(w.JD,errors='coerce')-2400000.5
    w['created']=day(w['Creation date'])
    w=w[w.Public.eq('Y')&w['Spec. type'].eq('Object')&w['Spec. ID'].notna()&w.created.lt(END)&w.observed.le(w.created)&w.observed.ge(58119)&w.parent.str.fullmatch(r'20(18|19|2[0-4])[a-z]+',na=False)]
    w=w.rename(columns={'Obj. RA':'ra','Obj. DEC':'dec','Obj. Type':'spec_type','Spec. ID':'spec_id','Instrument':'instrument','Internal name/s':'alias_list'}).dropna(subset=['ra','dec'])
    w.spec_type=w.spec_type.map(norm)
    w=w.sort_values(['observed','spec_id'])
    g=w.drop_duplicates('parent').set_index('parent')[['spec_type','spec_id','instrument','observed','created','ra','dec']].copy()
    g['spec_alias']=w.groupby('parent').alias_list.agg(lambda z:'|'.join(sorted(set(z.dropna()))))
    g['multi_type']=w.groupby('parent').spec_type.nunique()>1
    dist=np.linalg.norm(B.sky(w)-B.sky(g.loc[w.parent]),axis=1)*206264.806
    g['spec_span']=w.assign(dist=dist).groupby('parent').dist.max()
    x=c.join(g.rename(columns={'ra':'ra_spec','dec':'dec_spec'}),how='outer')
    x['ra']=x.ra.fillna(x.ra_spec);x['dec']=x.dec.fillna(x.dec_spec)
    x['cohort']=x.cohort.fillna('spectra_only')
    x['alias_list']=x.alias_list.fillna('')+'|'+x.spec_alias.fillna('')
    x['spec_offset']=np.linalg.norm(B.sky(x)-B.sky(g.reindex(x.index)),axis=1)*206264.806
    x=x.loc[x.dec.ge(-32)&x.ra.between(0,360)&x.dec.le(90)].copy()
    x['parent']=x.index;x.index.name='candidate'
    x['type']=x.tns_type.fillna(x.spec_type).fillna(x.loc_type)
    x['truth']=x.type.fillna('').map(family);x['random']=x.index.map(digest)
    z=x.alias_list.str.findall(ZTF).apply(lambda a:sorted(set(a)))
    x['hint']=z.map(lambda a:a[0] if len(a)==1 else '')
    x['multi_id']=z.str.len()>1
    x['evidence_conflict']=x.multi_type.eq(True)|x.spec_span.gt(3)|x.spec_offset.gt(3)|(x.spec_type.notna()&x.tns_type.notna()&x.tns_type.ne(x.spec_type))|(x.spec_type.notna()&x.loc_type.fillna('').map(family).isin(B.CL)&x.loc_type.ne(x.spec_type))
    return x
def screen(x):
    x=I.exclude(x)
    prior=pd.read_csv(A/'results/screen_exclusions.csv')
    master=df(B.V/'inputs/identity_records.csv.gz')
    x['earlier_index']=B.veto(x,prior)|B.veto(x,master)
    names=set()
    for vals in [master.aliases,master.index,master.parent,prior.aliases]:
        for a in vals:names.update(B.aliases(a))
    for f in ['screen.csv.gz','outside_screen.csv']:
        h=df(ROOT/'v101s/results'/f)
        for a in h.alias_list.dropna():names.update(B.aliases(re.sub(r'\s{2,}','|',a)))
        names.update(h.index.str.lower())
    x['previous_alias']=[bool(B.aliases(re.sub(r'\s{2,}','|',str(r.alias_list)),r.parent,k)&names) for k,r in x.iterrows()]
    x['block']=x.veto|x.taxonomy_hold|x.hold|x.known|x.earlier_index|x.previous_alias|x.multi_id
    return x
def go():
    x=make();print('Candidate count',len(x),flush=True);x=screen(x)
    x['blind_frame']=~x.block&x.cohort.eq('2024_census')&x.hint.ne('')&x.discovery.between(60310,60583)
    x['draw']=x.index.isin(x[x.blind_frame].nsmallest(240,'random').index)
    x['dated']=x.cohort.eq('2023_snapshot')&x.tns_modified.lt(60400)&x.tns_modified.ge(x.discovery)&x.objid.notna()
    late=x.cohort.eq('2024_census')&x.hint.ne('')&x.truth.eq('Ibc')
    x['target']=~x.block&~x.evidence_conflict&x.truth.isin(B.CL)&(x.dated|x.spec_id.notna()|late)
    x['query']=x.draw|x.target
    x['decision']=np.select([x.block,x.draw,x.target,x.evidence_conflict],['exclusion','survey_draw','catalogue','conflict'],default='out_of_scope')
    x.to_csv(R/'census.csv.gz',compression=dict(method='gzip',mtime=0))
    a=x.loc[x['query']].sort_index()
    a.to_csv(R/'search.csv')
    print('Frame, eligible for label-blind draw, selected',len(x),sum(x.blind_frame),sum(x.draw))
    print(pd.crosstab(a.cohort,a.truth),len(a),a.hint.ne('').sum())
    print(a.groupby(['dated','truth']).size(),flush=True)
if __name__=='__main__':go()
