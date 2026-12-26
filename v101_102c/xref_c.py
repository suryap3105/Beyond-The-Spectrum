"""Independent secondary search, including undated and later spectra for review only."""
from registry_c import *
def coord(v):
    s=v.astype(str).str.split(':',expand=True).apply(pd.to_numeric,errors='coerce')
    return np.where(v.str.startswith('-'),-1,1)*(abs(s[0])+s[1]/60+s[2]/3600)
def run():
    h=df(R/'recovery.csv');z=df(R/'reconciled.csv');x=df(OLD/'admission.csv').loc[z.index]
    a=pd.read_csv(PRE/'sources/spectra.gz',low_memory=False,skipinitialspace=True).rename(columns={'Obj. RA':'ra','Obj. DEC':'dec','Obj. Type':'type','IAU name':'name','Internal name/s':'keys'})
    b=pd.read_csv(ROOT/'v101s/sources/additional/bts_all.csv',low_memory=False).rename(columns={'IAUID':'name','ZTFID':'keys'})
    b['ra']=coord(b.RA)*15;b['dec']=coord(b.Dec)
    f=pd.read_csv(S/'catalogues/franken.gz').rename(columns={'Name':'name','RA':'ra','Dec':'dec','Spec. Class':'type'})
    f['keys']=f.name
    records=[]
    for source,w in [('WISeREP',a),('BTS',b),('FrankenBlast',f)]:
        w=w.copy()
        w['parent']=w.name.fillna('').str.replace(r'^(?:SN|AT)\s*','',regex=True).str.lower()
        w['type']=w.type.fillna('').astype(str).str.strip().map(norm)
        w.ra=pd.to_numeric(w.ra,errors='coerce');w.dec=pd.to_numeric(w.dec,errors='coerce')
        p=w.dropna(subset=['ra','dec'])
        ids={k:set() for k in x.index}
        for i,v in w['keys'].fillna('').str.findall(ZTF).items():
            for k in v:
                if k in ids:ids[k].add(i)
        names=w.groupby('parent').groups
        near=cKDTree(B.sky(p)).query_ball_point(B.sky(x),3/206264.806)
        for (oid,r),js in zip(x.iterrows(),near):
            nm=set(names.get(r.parent,[]));pos=set(p.index[js])
            j=sorted(nm|pos|ids[oid]);c=w.loc[j];classes=sorted(set(c.type)-{'','-','nan','None'})
            records.append(dict(object_id=oid,parent=r.parent,source=source,unknown=oid in h.index,status=r.status,
                matched=len(j),alias=len(ids[oid]),position=len(pos),name=len(nm),types='|'.join(classes),
                names='|'.join(sorted(set(c.parent)-{''})),conflict=any(family(t) in B.CL and family(t)!=r.truth for t in classes),
                spectra='|'.join(c['Spec. ID'].dropna().astype(str)) if source=='WISeREP' else ''))
    result=pd.DataFrame(records)
    result.to_csv(R/'crosscheck.csv',index=False)
    print(result.groupby(['source','unknown']).agg(matches=('matched',lambda a:sum(a>0)),conflicts=('conflict','sum')))
    print(result[(result.unknown&result.matched.gt(0))|result.conflict][['object_id','parent','source','matched','types','names']].head(14).to_string(index=False))
if __name__=='__main__':run()
