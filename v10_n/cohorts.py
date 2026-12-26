"""Isolate historical development parents from YSE and freeze the measurement views."""
from pathlib import Path
import sys,json,hashlib,tarfile,io,gzip
import numpy as np
import pandas as pd
import joblib
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'v10_m'))
from sample import roster,roles,xyz,J,K,L,C
from light import shape
P=json.loads((D/'protocol.json').read_text())
I=R/'v10/inputs'
S=R/'v102s/results'
OUT=D/'results'
OUT.mkdir(exist_ok=True)
ARC=3/206265
def stable(s):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:12],16)


def yse(h):
    # Do not ingest the catalogue's inferred classes, estimated peaks or transient redshifts.
    path=I/'yse_dr1_zenodo.tar.gz'
    assert hashlib.md5(path.read_bytes()).hexdigest()=='118c0f3cf86e214569836601e1acf0c8'
    tables={}; records=[]
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(path.read_bytes()))) as archive:
        for item in archive:
            if not item.isfile() or not item.name.endswith('.snana.dat'):
                continue
            ls=archive.extractfile(item).read().decode().splitlines()
            meta={l.split(':',1)[0]:l.split(':',1)[1].strip() for l in ls if ':' in l and not l.startswith('OBS:')}
            oid=meta['SNID']
            assert oid not in tables
            def get(key):
                try: return float(meta[key].split()[0])
                except (IndexError,KeyError,ValueError): return np.nan
            r=[l.split() for l in ls if l.startswith('OBS:')]
            d=np.array([[float(l[1]),'XYgriz'.index(l[2]),float(l[4]),float(l[5])] for l in r
                        if l[2] in list('XYgriz') and int(l[-1],0)==0 and float(l[5])>0],float).reshape(-1,4)
            d=np.unique(d[np.isfinite(d).all(1)],axis=0)
            tables[oid]=d
            records.append(dict(oid=oid,ra=get('RA'),dec=get('DECL'),ebv=get('MWEBV'),
              photoz=get('PHOTO_Z'),sep=get('SN_OFFSET_TO_VETTED_HOST_GALAXY_CENTER'),
              host=meta.get('VETTED_PS1_OBJID',''),cls=meta['SPEC_CLASS_BROAD'],subtype=meta['SPEC_CLASS']))
    info=pd.DataFrame(records).set_index('oid')
    old=pd.read_csv(I/'identity_records.csv.gz',low_memory=False)
    catalog=old[old.source=='YSE'].set_index('object_id').loc[info.index]
    info['role']=catalog.role
    assert info.index.is_unique and len(info)==2003
    protected=old.role.str.contains('eval|reserve|control|template',case=False,na=False)
    veto=old[old.parent.isin(old[protected].parent)]
    def near(frame):
        return cKDTree(xyz(frame.dropna(subset=['ra','dec']))).query(xyz(info))[0]<=ARC
    info['match_ztf']=info.index.isin(h.parent)|near(h)
    info['nonunique']=cKDTree(xyz(info)).query(xyz(info),k=2)[0][:,1]<=ARC
    info['reserved']=info.index.isin(veto.parent)|near(veto)
    info['label']=info.cls.map({'SN Ia':0,'SN II':1,'SN Ibc':2})
    # The label-free pool cannot contain any reserved, evaluation or target event.
    info['ssl_ok']=(info.role=='YSE train')&~info.reserved&~info.match_ztf&~info.nonunique&info.subtype.eq('NA')
    return info,tables


def host(h):
    g=pd.read_csv(S/'hosts.csv',low_memory=False).set_index('object_id').loc[h.index]
    assert g.cohort.eq('development').all()
    # Avoid passing the same catalogue galaxy between any partitions.
    unique=~g.galaxy.duplicated(False)
    valid=unique & g.discordant.eq(False) & (g.assoc_weight>=.5)&(g.rival_weight<.2)&(g.release_bound<=h.trigger)
    good=valid & (g[['err_g','err_r','err_i']].max(1)<=.35) & g[['g','r','i']].notna().all(1)
    photo=g.photo_z.where(g.photo_z.between(.001,.35))
    return pd.DataFrame(dict(active=good,portable=valid & photo.notna() & g.sep.ge(0),
        confidence=g.assoc_weight,gr=g.g-g.r,ri=g.r-g.i,rmag=g.r,
        radius=np.log1p(g.radius),offset=np.log1p(g.offset_norm),sep=np.log1p(g.sep),
        sb=g.r+2.5*np.log10(2*np.pi*g.radius**2),photoz=photo,z=g.z,
        received=g.live_eligible,galaxy=g.galaxy),index=h.index)


def thin(d,pattern):
    # Choose on time and filter only. No inspection of future flux or measurement errors.
    chosen=[0]; j=1
    for i in range(1,len(d)):
        t=d[i,0]-d[0,0]
        while j<len(pattern) and t>pattern[j,0]+1.5:
            j+=1
        if j==len(pattern): break
        if d[i,1]==pattern[j,1] and abs(t-pattern[j,0])<=1.5:
            chosen.append(i);j+=1
    return d[chosen]


def prepare(out):
    h,Y,sp,_=roster()
    info,tables=yse(h)
    raw=joblib.load(J/'views.joblib')
    streams=joblib.load(C/'streams.joblib')
    v=pd.read_csv(K/'visits.csv').query("arm=='H'").set_index('oid')
    lim=joblib.load(S/'limits.joblib')[:len(h)]
    assert np.array_equal(h.index,np.load(R/'v102c/results/features.npz')['ids'][:len(h)])
    patterns={0:[],1:[]}
    history={}; limits={}; extra={}
    for i,o in enumerate(h.index):
        limits[o]=lim[i]
        if sp[i]:
            a,l=streams[o]
            assert np.array_equal(l,lim[i])
            ix=np.fromstring(v.at[o,'selected'],sep=' ',dtype=int)
            q=a[ix]; d=q[(q[:,4]==0)&np.isfinite(q[:,2]),:4]
            assert len(d) and d[0,0]==a[0,0]
            pattern=d[:,:2].copy();pattern[:,0]-=pattern[0,0]
            patterns[int(pattern[0,1])].append((o,pattern))
            extra[o]=a[(a[:,4]==0)&np.isfinite(a[:,2])&(a[:,0]-a[0,0]<=90),:4]
        else:
            d=raw[o]['H']
            extra[o]=raw[o]['dense']
        history[o]=d
    def donor(d,o,k=None):
        pool=patterns[int(d[0,1])]
        if k is not None:
            allowed=training[k];pool=[p for p in pool if p[0] in allowed]
        return pool[stable(o)%len(pool)]
    training=[set(h.index[roles(k,h)[0]]) for k in range(5)]
    rows=[];label_free={};views={}
    for o,t in info.iterrows():
        b=tables[o];ztf=b[b[:,1]<2]
        z0=np.flatnonzero(ztf[:,2]>=3*ztf[:,3])
        if len(z0)==0:continue
        start=ztf[z0[0],0]
        z=ztf[(ztf[:,0]>=start)&(ztf[:,0]<=start+90)]
        # A same-time nondetection in the other filter must not replace the first trigger.
        if z[0,2]<3*z[0,3]:
            z=z[np.flatnonzero(z[:,2]>=3*z[:,3])[0]:]
        if t.ssl_ok and len(z)>=5:label_free[o]=z
        if t.match_ztf or t.nonunique or pd.isna(t.label):continue
        a=b[(b[:,0]>=start)&(b[:,0]<=start+90)]
        ir=a[a[:,1]>=4]
        if len(z)<10 or len(np.unique(np.floor(z[:,0])))<5 or len(set(z[:,1]))<2 or len(ir)<2:continue
        source,pattern=donor(z,o)
        c=thin(z,pattern)
        e=np.vstack([c,ir[ir[:,0]<=c[-1,0]]])
        views[o]=dict(A=a,B=z,C=c,E=e)
        rows.append(dict(oid=o,donor=source,nA=len(a),nB=len(z),nC=len(c),nE=len(e),
              target_visits=len(pattern),deadline=c[-1,0]-start,trigger=start,
              additional=len(e)-len(c),two_nights=len(np.unique(np.floor(c[:,0])))>=2))
    frame=pd.DataFrame(rows).set_index('oid').join(info)
    assert set(frame.index).isdisjoint(label_free) and not info.loc[list(label_free),'reserved'].any()
    info['included']=info.index.isin(frame.index)
    info['pretrain']=info.index.isin(label_free)
    info.to_csv(out/'yse_screen.csv')
    frame.to_csv(out/'matched.csv')
    host(h).to_csv(out/'hosts.csv')
    # A second same-parent comparison on ZTF dated spectral records. Use only in-fold training masks.
    dense={}
    for i in np.flatnonzero(~sp & h.spec_obs.notna().values):
        o=h.index[i];d=extra[o];source,pattern=donor(d,o,int(h.fold.iloc[i]))
        dense[o]=(source,thin(d,pattern))
    print('Matched YSE',frame.groupby('cls').size().to_dict(),'extra bands',sum(frame.additional>0),
          'unlabelled',len(label_free),'dated dense',len(dense),flush=True)
    joblib.dump((history,extra,limits,dense,views,label_free),out/'observed.joblib',compress=2)

if __name__=='__main__':
    prepare(OUT)
