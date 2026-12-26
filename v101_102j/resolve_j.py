from acquire_j import *
def run(live):
    lock();w=csv('registry');q=w[~w.identified].drop_duplicates('oid').set_index('oid')
    E.F.S=S/'tap'
    assert q.index.str.fullmatch('ZTF[0-9]{2}[a-z]{7}').all()
    obj=E.F.csv('SELECT oid,meanra,meandec,firstmjd FROM ztf.object WHERE oid IN ('+','.join("'"+o+"'" for o in sorted(q.index))+')','secondary',live).set_index('oid').reindex(q.index)
    q['ra']=obj.meanra;q['dec']=obj.meandec
    a=pd.concat([tns(p) for p in sorted((R/'v101_102c/sources/catalogues').glob('SN*.gz'))]).drop_duplicates('parent').dropna(subset=['ra','dec']).reset_index(drop=True)
    matches=cKDTree(sky(a));q['hits']=0
    for oid,t in q.dropna(subset=['ra','dec']).iterrows():
        ii=matches.query_ball_point(sky(q.loc[[oid]])[0],3/206265)
        q.at[oid,'hits']=len(ii)
        if len(ii)==1:
            r=a.iloc[ii[0]];q.at[oid,'parent']=r.parent;q.at[oid,'alias_list']=r.aliases+'|'+oid
            q.at[oid,'consistent']=r.type==t.reg_type
    q['parent']=q.parent.fillna(q.hint)
    ok=q.ra.notna()&q.dec.notna();b=q[ok].copy()
    x=veto(b)
    for p in [PRE/'exclusions.csv.gz',D/'exclusions.csv.gz',D/'literature_exclusions.csv.gz']:
        old=pd.read_csv(p);x|=B.veto(b,old)|B.veto(b.assign(parent=b.alias_list+'|'+b.parent),old)
    q.loc[ok,'prior']=x
    q['identified']=ok
    table(q.reset_index(),'secondary')
    b=b.assign(aliases=b.alias_list,stage='J_secondary')
    b[['ra','dec','aliases','parent','stage','V11_eligible']].to_csv(D/'secondary_exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print(q[['parent','identified','hits','consistent','prior']])
if __name__=='__main__':run('live' in sys.argv)
