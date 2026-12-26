"""Gate F. Join only identity columns. The lock roster never leaves this process."""
from guard import *
import re, math
from collections import defaultdict, Counter
from functools import lru_cache
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

tns=re.compile(r'20[1-3]\d[a-z]{1,7}')
ztf=re.compile(r'ztf\d{2}[a-z]{7}')
pos_pairs=[('ra','dec'),('ra_deg','dec_deg'),('position_ra','position_dec'),
           ('RA (degrees)','Dec (degrees)'),('ra_hms','dec_dms'),('RA','Dec')]
name_fields={'parent','oid','object_id','name','canonical_parent','aliases','alias','alias_list',
             'earlier_aliases','id','identity','TNS Name','TNS Discovery Name','ATLAS Name','tns','IAUID'}
allow=name_fields|{col for pair in pos_pairs for col in pair}
sources=[]
@lru_cache(maxsize=250000)
def tidy(x):
    s=re.sub(r'[^a-z0-9]','',str(x).lower())
    return re.sub(r'^(?:sn|at)(?=20\d\d[a-z])','',s)
@lru_cache(maxsize=250000)
def tokens(x):
    if not x:return ()
    keys=set()
    for v in re.split(r'[|,;/\n]+',x.lower()):
        v=v.strip()
        # Preserve multi-part IAU designations and separate space-delimited aliases.
        v=re.sub(r'\b(sn|at|ztf|atlas|asassn|ps1?|gsnst)\s+(?=\d)',r'\1',v)
        for w in v.split():
            s=tidy(w)
            if tns.fullmatch(s) or ztf.fullmatch(s) or re.fullmatch(
                r'(?:atlas|asassn|ps1?|ptf|iptf|gaia|css|master|des|dlt|snls|lsq|ogle|kait|crt[s]?|tess|panstarrs|ysei?|ztf|wise|decam|tnts|swift|fink|alerce|gaiasn|smarts|gtn|kiso|kowa|kmt|pesssto|kats|kaitsn|pso|xmm|atlashko|gw|gds|kps|sss|tns|sm|desai|br[a-z]+)\d{1,5}[a-z0-9]{1,25}',s):
                keys.add(s)
            elif re.fullmatch(r'[a-z]{2,15}\d{2,6}[a-z][a-z0-9]{1,15}',s):
                keys.add(s)
    return tuple(sorted(keys))
def angle(v,ra=False):
    if ':' not in str(v):return float(v)
    a,b,c=[float(x) for x in str(v).strip().lstrip('+-').split(':')]
    if not (0<=b<60 and 0<=c<60):raise ValueError('bad sexagesimal angle')
    return (-1 if str(v).strip().startswith('-') else 1)*(a+b/60+c/3600)*(15 if ra else 1)
def sky(r,d):
    try:x,y=angle(r,True),angle(d)
    except (TypeError,ValueError):return None
    if not (0<=x<360 and -90<=y<=90):return None
    return x,y
def vector(xy):
    x,y=np.radians(np.array(xy,dtype=float).reshape(-1,2)).T
    return np.column_stack([np.cos(x)*np.cos(y),np.sin(x)*np.cos(y),np.sin(y)])
def chord(r):
    return 2*np.sin(np.radians(r/3600)/2)
def projected(path,df):
    sources.append(dict(path=path,columns='|'.join(df.columns),rows=len(df),
                        sha256=sha(df.to_csv(index=False,lineterminator='\n').encode())))
    return df
def project_csv(path):
    assert not ('v11' in path.lower() or 'g7/' in path.lower())
    cols=allow-{'id'} if path!='v101_102i/crosswalk.csv' else allow
    df=pd.read_csv(ROOT/path,dtype=str,usecols=lambda x:x in cols,keep_default_na=False,low_memory=False)
    assert len(df.columns) and set(df.columns)<=allow
    return projected(path,df)
def identity_list(cfg):
    base=ROOT/'oanet_0.8'
    receipt=json.loads(check(base/'preregistration/FINAL_LOCK.json',cfg['receipt_sha256']))
    assert receipt['ids_sha256']==cfg['ids_sha256'] and receipt['parent_count']==cfg['ids_n']
    raw=check(base/'data/processed/FINAL_TEST_IDS.txt',cfg['ids_sha256'])
    ids=raw.decode().splitlines()
    assert ids==sorted(set(ids)) and len(ids)==956 and all(ztf.fullmatch(x.lower()) for x in ids)
    path='oanet_0.8/data/processed/bts.parquet'
    cols=cfg['bts_fields']
    assert set(cols)=={'oid','parent','IAUID','RA','Dec'}
    df=pq.ParquetFile(ROOT/path,pre_buffer=False).read(columns=cols).to_pandas().fillna('')
    assert set(df.columns)==set(cols)
    projected(path,df)
    one=df[df.oid.isin(ids)].copy()
    assert len(one)==len(ids) and set(one.oid)==set(ids) and one.parent.is_unique
    assert one.parent.map(tidy).equals(one.IAUID.map(tidy))
    assert one.parent.map(tidy).str.fullmatch(tns).all()
    assert all(sky(r,d) is not None for r,d in zip(one.RA,one.Dec))
    return one,df

class Graph:
    def __init__(self):
        self.root={}
        self.records=[]
        self.points=defaultdict(set)
        self.byfile=defaultdict(set)
    def get(self,k):
        self.root.setdefault(k,k)
        while self.root[k]!=k:
            self.root[k]=self.root[self.root[k]]
            k=self.root[k]
        return k
    def ingest(self,path,df):
        fields=[i for i,k in enumerate(df.columns) if k in name_fields]
        pair=next(((df.columns.get_loc(a),df.columns.get_loc(b)) for a,b in pos_pairs if a in df and b in df),None)
        for row in df.itertuples(index=False,name=None):
            keys={s for i in fields for s in tokens(str(row[i]))}
            if not keys:continue
            self.byfile[path].update(keys)
            anchor=min(keys)
            for k in sorted(keys):
                a,b=self.get(anchor),self.get(k)
                if a!=b:self.root[max(a,b)]=min(a,b)
            point=sky(row[pair[0]],row[pair[1]]) if pair else None
            if point is not None:
                for k in keys:self.points[k].add(point)
            self.records.append((anchor,point))
    def grouped(self):
        self.xy=defaultdict(set)
        self.ident=defaultdict(set)
        for k in list(self.root):self.ident[self.get(k)].add(k)
        for k,point in self.records:
            if point is not None:self.xy[self.get(k)].add(point)

def row_keys(r):
    keys={tidy(r.parent)}
    if pd.notna(r.oid) and str(r.oid).strip():keys.add(tidy(r.oid))
    return keys
def index_points(graph,roots):
    items=[(k,v) for k in sorted(roots) for v in sorted(graph.xy[k])]
    assert len(items)>0
    return cKDTree(vector([v for k,v in items])),[k for k,v in items]
def geometry(points,index,inner,outer):
    tree,owners=index
    if not points:return set(),set()
    vectors=vector(sorted(points))
    def near(d):
        return {owners[i] for matches in tree.query_ball_point(vectors,chord(d)+1e-15) for i in matches}
    first=near(inner)
    return first,near(outer)-first
def spread(points,limit):
    if len(points)<2:return False
    a=vector(sorted(points))
    return any(np.linalg.norm(a[i+1:]-a[i],axis=1).max()>chord(limit) for i in range(len(a)-1))

def exclusions(a,tr,old):
    path='ibc_comparison/precision/cohort.csv'
    check(ROOT/path,old['sources'][path])
    m=pd.read_csv(ROOT/path,usecols=['parent','oid','start'],float_precision='round_trip').set_index('parent')
    last=tr.start.max()+90
    assert abs(last-mjd(old['last_development_endpoint']))<1e-6
    ceiling=min(a[a.block.eq('2021-23')].start.min(),mjd('2021-01-01'))
    candidates=m[(m.start>last)&(m.start>=mjd('2020-01-01'))&(m.start+90<ceiling)]
    extra=candidates[~candidates.index.isin(a.parent)].copy()
    check(R1/'flow.csv',old['sources']['risk_control/run/flow.csv'])
    flow=pd.read_csv(R1/'flow.csv',usecols=['parent','role','source']).set_index('parent')
    assert len(candidates)==old['date_only_eligible_total'] and len(extra)==old['date_only_extra_controls']==3
    assert flow.loc[extra.index,'role'].eq('unused').all() and flow.loc[extra.index,'source'].eq('core').all()
    assert not extra.oid.isin(a.oid).any()
    extra['trigger_utc']=pd.Timestamp('1858-11-17')+pd.to_timedelta(extra.start,unit='d')
    extra['disposition']='exclude'
    extra['reason']='R1 unused row outside parents manifest, no frozen admission decision'
    save('excluded_controls.csv',extra.reset_index().sort_values('start'))

def main():
    cfg,p,old,spec=require()
    cs=cfg['identity']
    one,bts=identity_list(cs)
    a=roles()
    tr=a[a.role.isin(p['population']['training_roles'])].copy()
    assert len(tr)==cs['training_frame'] and int((~tr.prior_certified).sum())==cs['focus']
    zcal=a[a.role.eq('calibration')&a.survey.eq('ZTF')]
    ev=a[a.block.eq('2021-23')]
    assert len(zcal)==499 and len(ev)==2764
    g=Graph()
    g.ingest('BTS',bts)
    files=['ibc_comparison/early/objects.csv','ibc_comparison/extended/objects.csv',
           'ibc_comparison/direct/rare_training.csv','v10/features/cohort.csv']+cs['alias_tables']
    for pat in cs['additional_alias_globs']:
        files.extend(sorted(x.relative_to(ROOT).as_posix() for x in ROOT.glob(pat)
                     if 'v11' not in x.as_posix().lower() and '/g7/' not in x.as_posix().lower()))
    for path in dict.fromkeys(files):
        g.ingest(path,project_csv(path))
    # R1 pairings are verified inputs. No report-only parent contributes an edge.
    for frame in [tr,zcal,ev]:
        g.ingest('manifest',frame[['parent','oid']].fillna(''))
    g.grouped()
    gids={tidy(k) for k in one.oid}
    names={tidy(k) for k in one.parent}
    roots={g.get(k) for k in gids}
    assert len(gids)==len(names)==956 and roots=={g.get(k) for k in names}
    zroots={g.get(tidy(x)) for x in zcal.parent}
    eroots={g.get(tidy(x)) for x in ev.parent}
    troots=Counter(g.get(tidy(x)) for x in tr.parent)
    gi=index_points(g,roots)
    zi=index_points(g,zroots)
    ei=index_points(g,eroots)
    ti=index_points(g,troots)
    atlas=g.byfile[cs['alias_tables'][0]]
    inner=cs['radius_arcsec']
    outer=cs['borderline_through_arcsec']
    flags=[]
    for idx,r in tr.iterrows():
        key=tidy(r.parent)
        root=g.get(key)
        raw=row_keys(r)
        comp=g.ident[root]
        pos=g.xy[root]
        spatial,ring=geometry(pos,gi,inner,outer)
        z1,z2=geometry(pos,zi,inner,outer)
        e1,e2=geometry(pos,ei,inner,outer)
        t1,t2=geometry(pos,ti,inner,outer)
        with_ztf=any(ztf.fullmatch(k) for k in comp)
        official=sum(bool(tns.fullmatch(k)) for k in comp)
        invalid=not (tns.fullmatch(key) and pos and
                    (r.survey=='ATLAS' and key in atlas or r.survey=='ZTF' and ztf.fullmatch(tidy(r.oid))))
        hit_id=bool(raw & gids)
        hit_name=bool(raw & names)
        hit_alias=root in roots and not (hit_id or hit_name)
        hit_other=bool((t1|t2)-{root}) or troots[root]>1
        fields=dict(g7_direct_ztf=hit_id,g7_direct_tns=hit_name,g7_alias_only=hit_alias,
             g7_position_1p5=bool(spatial),g7_position_only=bool(spatial) and root not in roots,
             g7_caution_ring=bool(ring),g7_multiple=len(spatial|ring)>1,
             conflicting_positions=spread(pos,outer),incomplete=invalid,multiple_tns=official>1,
             development_neighbor=hit_other,ztf_cal_identity=root in zroots,ztf_cal_sky=bool(z1|z2),
             evaluation_identity=root in eroots,evaluation_sky=bool(e1|e2))
        reasons=[k for k,v in fields.items() if v]
        flags.append(dict(manifest_row=idx,prior_certified=bool(r.prior_certified),survey=r.survey,
             role=r.role,source=r.source,tns_key=bool(tns.fullmatch(key)),
             ztf_id_or_alias=with_ztf,position_count=len(pos),other_keys=len(comp-raw),
             **fields,eligible=not reasons,reason='|'.join(reasons) or 'clear_under_registered_keys'))
    f=pd.DataFrame(flags)
    save('training_clearance.csv',f)
    save('identity_by_role.csv',f.groupby(['prior_certified','role','survey']).agg(
        n=('eligible','size'),cleared=('eligible','sum'),ztf_keys=('ztf_id_or_alias','sum'),
        positions=('position_count',lambda s:int((s>0).sum()))).reset_index())
    for entry in sources:
        path=entry['path']
        keys=g.byfile[path if path!='oanet_0.8/data/processed/bts.parquet' else 'BTS']
        entry['training_components']=len({g.get(k) for k in keys}&set(troots))
        entry['lock_components']=len({g.get(k) for k in keys}&roots)
    save('identity_sources.csv',pd.DataFrame(sources))
    exclusions(a,tr,old)
    def summary(s):
        return dict(total=len(s),cleared=int(s.eligible.sum()),excluded=int((~s.eligible).sum()),
            **{k:int(s[k].sum()) for k in fields},tns=int(s.tns_key.sum()),ztf=int(s.ztf_id_or_alias.sum()),
            coordinates=int(s.position_count.gt(0).sum()),extra_keys=int(s.other_keys.gt(0).sum()))
    result=dict(**code(),locked_ids=len(gids),locked_names=len(names),lock_coordinates=len(one),
           lock_components=len(roots),lock_alias_collision=len(roots)!=len(gids),
           calibration_alias_intersections=len(zroots&roots),evaluation_alias_intersections=len(eroots&roots),
           lock_alias_keys_extra=sum(len(g.ident[k]) for k in roots)-len(gids)-len(names),
           role_identity_collision=bool(zroots&eroots) or len(zroots)!=len(zcal) or len(eroots)!=len(ev),
           projected_sources=len(sources),all_development=summary(f),focus=summary(f[~f.prior_certified]),
           prior=summary(f[f.prior_certified]),calibration_controls_excluded=3,
           calibration_controls_retained=old['eligible_with_existing_gate'],
           inherited_ancestry_clear=bool(f.eligible.all() and len(roots)==956),
           reference='P0' if f.eligible.all() else 'P0_prime',
           outputs=hashes(['training_clearance.csv','identity_by_role.csv','identity_sources.csv','excluded_controls.csv']))
    write('identity_check.json',result)
    print(json.dumps({k:result[k] for k in ['focus','prior','lock_components','lock_alias_keys_extra','calibration_alias_intersections','evaluation_alias_intersections','role_identity_collision','reference']}))
if __name__=='__main__':
    raise SystemExit("Run the registered correction via F/confirm.py to preserve the initial audit.")
