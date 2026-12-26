"""Optional historical enlargement. Keep all OANet split exclusions and flag retrospective labels."""
from fit_bank import *
from cohorts import family,clip,screen,sphere,cKDTree,CUT
from common import OA


def select():
    flow=pd.read_csv(OA/'results/flow.csv')
    old=pd.read_parquet(OUT.parent/'oanet_0.8/data/processed/development.parquet',columns=['oid'])
    d,_=load()
    d=d[(d.available_mjd<CUT)&~d.index.isin(old.oid)&~d.parent.isin(flow.parent)].copy()
    d['family']=d.subtype.map(family)
    d=d[d.family.ne('exclude')]
    assert (d.family==d.truth).all()
    xyz=sphere(d.ra,d.dec)
    near=cKDTree(sphere(flow.ra,flow.dec)).query(xyz)[0]<=2*np.sin(np.radians(10/3600)/2)
    d=d[~near&~screen(xyz)]
    v=joblib.load(ROOT/'inputs/visits.joblib')
    c={k:clip(v[k][0]) for k in d.index}
    ids=[k for k,a in c.items() if a is not None and a[0,0]+90<CUT and len(a)>=3]
    d=d.loc[ids].copy()
    d['label']=d.subtype
    d['survey']='ZTF'
    d['ext0'],d['ext1']=d.MWEBV*3.3,d.MWEBV*2.29
    d['zp']=27.5
    d['z']=d.redshift
    d['start']=[c[k][0,0] for k in ids]
    assert d.parent.is_unique and not d.parent.isin(flow.parent).any() and (d.start+90<CUT).all()
    return d,c


if __name__=='__main__':
    d,c=select()
    print('Additional parents',len(d),d.label.value_counts(),flush=True)
    d[['parent','family','label','z','start','available_mjd','label_available_mjd']].to_csv(CACHE/'extra.csv')
    with Parallel(n_jobs=2) as pool:
        for day in [30,60,90]:
            save(pool,d,c,f'extra_{day}',day)
