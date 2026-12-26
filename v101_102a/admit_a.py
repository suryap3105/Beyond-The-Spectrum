"""Apply the same historical exposure and identity requirements after a coordinate match."""
from identify_a import *
from lookup_a import lookup,candidates
from dust import calibrate
from scipy.spatial import cKDTree
def match():
    h=candidates();v=lookup(False).rename(columns={'meanra':'ra','meandec':'dec'}).set_index('oid')
    assert v.index.is_unique
    xyz=B.sky(v)
    dist,idx=cKDTree(xyz).query(B.sky(h),k=2)
    h['sep']=dist[:,0]*206264.806;h['second_sep']=dist[:,1]*206264.806
    h['oid']=v.index.to_numpy()[idx[:,0]];h.loc[h.sep>3,'oid']=None
    h['reason']=np.select([h.oid.isna(),h.second_sep.le(3),h.oid.duplicated(False)],['not_found','multiple','shared'],default='matched')
    x=h.query("reason=='matched'").set_index('oid').copy()
    x['object_ra']=v.loc[x.index,'ra'];x['object_dec']=v.loc[x.index,'dec']
    x['firstmjd']=v.loc[x.index,'firstmjd']
    x['ref_ra']=x.ra;x['ref_dec']=x.dec;x.ra=x.object_ra;x.dec=x.object_dec
    x=exclude(x)
    b=pd.read_csv(A.parent/'sources/additional/bts_all.csv',low_memory=False)
    b['parent']=b.IAUID.str.replace(r'^(?:AT|SN)\s*','',regex=True).str.lower()
    b['kind']=b.type.fillna('').str.strip().replace(B.CONTROL)
    pid=b.groupby('ZTFID').parent.agg(set).to_dict();aliases=b.groupby('parent').ZTFID.agg(set).to_dict()
    labels=b.groupby('parent').kind.agg(set).to_dict()
    x['conflict']=[bool(pid.get(o,set())-{r.parent} or aliases.get(r.parent,set())-{o} or labels.get(r.parent,set())-{r.type}) for o,r in x.iterrows()]
    x['status']=np.select([x.veto|x.taxonomy_hold,x.known,x.hold,x.conflict,~x.index.str.fullmatch('ZTF[12][0-9][a-z]{7}'),x.firstmjd>x.observed],
            ['prior_identity','earlier_frame','hold','catalogue_conflict','bad_id','after_spectrum'],default='fetch')
    h.loc[x.parent,'reason']=x.status.values
    h.to_csv(R/'matches.csv')
    x.index.name='object_id';x.to_csv(R/'counterparts.csv')
    t=x[x.status=='fetch'].copy()
    assert not t.parent.duplicated().any() and len(t)
    t['MWEBV']=calibrate(t)
    t[['ra','dec','ref_ra','ref_dec','MWEBV']].to_csv(R/'request.csv')
    print(pd.crosstab(h.reason,h.truth),flush=True)
def incoming(live=False):
    t=df(R/'request.csv')
    return get(t.index,'extra',['detection','non_detection','forced_photometry'],live)
if __name__=='__main__':
    match()
    if 'live' in sys.argv:
        x=incoming(True);print({k:(len(v),v.oid.nunique()) for k,v in x.items()})
