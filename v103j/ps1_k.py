"""PS1-MDS historical development intake only. Never use a photometric class as truth."""
from base_k import *
from catalog_k import vz,ps_get,io,zipfile
from scipy.spatial import cKDTree
from acquire_j import sky
def spec(name,src):
    lines=vz(name,src).split('#Table')[1].splitlines()
    a=[q.split('\t') for q in lines[1:] if q and not q.startswith('#') and '\t' in q]
    t=pd.DataFrame(a[3:],columns=a[0]).apply(lambda x:x.str.strip())
    return t
def previous(q):
    old=j.veto(q)
    for path in [j.PRE/'exclusions.csv.gz',j.PRE/'alias_holds.csv',J/'exclusions.csv.gz',J/'secondary_exclusions.csv.gz',J/'literature_exclusions.csv.gz']:
        b=pd.read_csv(path)
        if len(b):
            old|=B.veto(q,b)|B.veto(q.assign(parent=q.alias_list+'|'+q.parent),b)
            names=set()
            for v in b.aliases.dropna():names.update(B.aliases(v))
            old|=np.array([bool(B.aliases(a,b,o)&names) for o,a,b in zip(q.index,q.alias_list,q.parent)])
    return old
def run():
    lock();u=spec('cfa_ps','J/ApJ/905/94');v=spec('cfa_ps2','J/ApJ/905/93')
    print('catalogues',len(u),len(v),u.columns.tolist()[:8],flush=True)
    types={'SNIa':'Ia','SNII':'II','SNIbc (Ib)':'Ib','SNIbc (Ic)':'Ic'}
    q=u[u.Type.isin(types)].copy().set_index('PScID')
    assert q.index.is_unique
    q.index.name='oid';q['kind']=q.Type.map(types)
    q['parent']=q.Name.str.lower().where(q.Name.ne(''),q.index.to_series().str.lower())
    q['alias_list']=q.index.to_series()+'|'+q.Name+'|'+q.IAU.str.replace(' ','',regex=False)
    q['hint']='';q['multi_id']=q.parent.duplicated(False)
    q['ra']=q.RAJ2000.astype(float);q['dec']=q.DEJ2000.astype(float)
    q['redshift']=pd.to_numeric(q.z,errors='coerce')
    q['spectral']=v.groupby('Name').Class.agg(lambda x:'|'.join(sorted(set(x)-{''}))).reindex(q.index).fillna('')
    q['concordant']=q.Type.eq(q.spectral)
    q['close']=cKDTree(sky(q)).query(sky(q),k=2)[0][:,1]*206265<3.
    print(q.groupby('kind').concordant.agg(['size','sum']),flush=True)
    q['prior']=previous(q);q['V11_eligible']=False
    q['aliases']=q.alias_list;q['stage']='V103J_PS1'
    q[['ra','dec','parent','aliases','stage','V11_eligible']].to_csv(D/'exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    meta=json.loads(fetch('ps','https://zenodo.org/api/records/3974950'))
    blob=ps_get(next(r for r in meta['files'] if r['key'].endswith('zip')))
    z=zipfile.ZipFile(io.BytesIO(blob));paths={v.split('_')[-1].split('.')[0]:v for v in z.namelist() if v.endswith('.snana.dat') and '/.' not in v}
    out=[];curves={};log=[]
    for o,a in q.iterrows():
        r=dict(oid=o,found=o in paths,position=False,g=0,r=0,nights=0,span=0,pairs=0,precise=0,ready=False);log.append(r)
        if o not in paths:continue
        lines=z.read(paths[o]).decode('latin1').splitlines()
        fields={l.split(':')[0]:l.split(':')[1].strip().split()[0] for l in lines if ':' in l and l.split(':')[0] in ['RA','DECL','SNID','SEARCH_PEAKMJD','MWEBV','REDSHIFT_FINAL']}
        if fields.get('SNID')!=o:continue
        sep=np.hypot((float(fields['RA'])-a.ra)*np.cos(np.radians(a.dec)),float(fields['DECL'])-a.dec)*3600
        if sep>2:continue
        r['position']=True
        if a.prior or a.multi_id or a.close or not a.concordant:continue
        if not .001<a.redshift<1.5 or abs(float(fields['REDSHIFT_FINAL'])-a.redshift)>.005:continue
        if 'SEARCH_PEAKMJD' not in fields:continue
        peak=float(fields['SEARCH_PEAKMJD']);ebv=float(fields['MWEBV'])
        # Identify archival event season only. Reference peak is never a classifier input.
        obs=[]
        for line in lines:
            if not line.startswith('OBS:'):continue
            b=line.split()
            if b[2] not in ('g','r'):continue
            t,f,e=map(float,[b[1],b[4],b[5]])
            if np.isfinite([t,f,e]).all() and e>0 and peak-45<=t<=peak+90:obs.append([t,int(b[2]=='r'),f,e])
        if not obs:continue
        d=np.array(sorted(obs));d=d[np.r_[True,(np.diff(d[:,0])!=0)|(np.diff(d[:,1])!=0)]]
        start=d[d[:,2]>=5*d[:,3]]
        if len(start)==0:continue
        trigger=start[0,0];d=d[(d[:,0]>=trigger)&(d[:,0]<=trigger+90)]
        pos=d[d[:,2]>=3*d[:,3]]
        n=[len(set(np.floor(pos[pos[:,1]==b,0]))) for b in (0,1)]
        pairs=V.pairs(d,ebv);precise=pairs[pairs[:,2]<=.25]
        gap=np.ptp(pos[:,0]);nights=len(set(np.floor(pos[:,0])))
        ready=min(n)>=3 and nights>=5 and gap>=10 and len(precise)>=2 and np.ptp(precise[:,0])>=3
        r.update(g=n[0],r=n[1],span=gap,nights=nights,pairs=len(pairs),precise=len(precise),ready=ready,trigger=trigger,ebv=ebv)
        if ready:
            curves[o]=d
            out.extend([(o,*p) for p in d])
    a=q.join(pd.DataFrame(log).set_index('oid'));table(a.reset_index(),'ps1')
    print(a.groupby('kind')[['prior','concordant','found','position','ready']].sum(),flush=True)
    print(a[a.kind.isin(['Ib','Ic'])][['Name','kind','redshift','prior','concordant','g','r','precise','ready']].to_string())
    table(pd.DataFrame(out,columns=['oid','mjd','band','flux','error']),'ps1_measurements')
    np.savez_compressed(D/'ps1.npz',**curves)
if __name__=='__main__':run()
