"""Unique pre-cutoff positions, then identity vetoes and measurements without type labels."""
from screen_b import *
from lookup_a import cones
from dust import calibrate
def query(live):
    h=df(R/'search.csv')
    F.S.mkdir(exist_ok=True)
    todo=[(h.iloc[i:i+24],i,live) for i in range(0,len(h),24)]
    print('Queries',len(todo),len(h),flush=True)
    with ThreadPoolExecutor(2) as w:a=list(w.map(cones,todo))
    v=pd.concat([t for t in a if len(t)],ignore_index=True).drop_duplicates()
    assert v.oid.is_unique and v.firstmjd.lt(END).all()
    return v.rename(columns={'meanra':'ra','meandec':'dec'}).set_index('oid')
def prepare(live=False):
    v=query(live);v.to_csv(R/'counterparts.csv')
    h=df(R/'search.csv')
    dist,ix=cKDTree(B.sky(v)).query(B.sky(h),k=2)
    h['sep']=dist[:,0]*206264.806;h['second']=dist[:,1]*206264.806
    h['oid']=v.index.to_numpy()[ix[:,0]]
    h.loc[h.sep>3,'oid']=None
    h['match']=np.select([h.oid.isna(),h.second.le(3),h.oid.duplicated(False),
                           h.hint.notna()&h.oid.ne(h.hint)],['missing','ambiguous','shared','conflict'],default='match')
    x=h[h.match.eq('match')].set_index('oid').copy()
    x['ref_ra']=x.ra;x['ref_dec']=x.dec
    x['ra']=v.ra;x['dec']=v.dec;x['firstmjd']=v.firstmjd
    x.index.name='object_id'
    x=screen(x)
    assert x.parent.is_unique and x.index.is_unique
    x['final']=np.select([x.block,~x.index.str.fullmatch(ZTF)],['previous','invalid'],default='fetch')
    h.loc[x.parent,'match']=x.final.values
    h.to_csv(R/'matches.csv')
    x=x[x.final.eq('fetch')].copy()
    x['MWEBV']=calibrate(x)
    x.to_csv(R/'requests.csv')
    print(h.match.value_counts().to_dict(),flush=True)
    print(x.groupby(['cohort','truth'],dropna=False).size(),flush=True)
    return x
def retrieve(x,live):
    a=F.get(x.index,'parents',['detection','forced_photometry','non_detection'],live)
    for k,v in a.items():print(k,len(v),v.oid.nunique(),flush=True)
    return a
if __name__=='__main__':
    live='live' in sys.argv
    x=prepare(live)
    retrieve(x,live)
