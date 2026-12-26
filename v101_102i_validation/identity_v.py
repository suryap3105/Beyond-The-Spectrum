from base_v import *
from catalog_v import lookup
from astropy.coordinates import SkyCoord
def main():
    lock();h=csv('ptf').fillna('');assert len(h)==100
    if 'error' in h:assert h.error.eq('').all()
    records=[r.split('\t') for r in lookup(False).splitlines() if r.strip() and not r.startswith('#')][3:]
    w={r[0].strip():[v.strip() for v in r] for r in records}
    h['viz_type']=[w.get(k,['',''])[1] for k in h.suffix]
    h['taxonomy_issue']=(h.viz_type.ne('')&h.viz_type.ne(h.reg_type.str[3:]))|(h.published.ne('')&h.published.ne(h.reg_type))
    h['added_position']=False;h['position_conflict']=False
    h['parent']='ptf'+h.suffix
    h['alias_list']=h.aliases+'|'+h.parent+'|i'+h.parent
    h['hint']='';h['multi_id']=False
    for j,r in h.iterrows():
        if r.RAraw and r.DEraw:
            p=SkyCoord(r.RAraw,r.DEraw,unit=('hourangle','deg'))
            if str(r.ra) and p.separation(SkyCoord(float(r.ra),float(r.dec),unit='deg')).arcsec>3:h.at[j,'position_conflict']=True
            else:h.at[j,'ra']=p.ra.deg;h.at[j,'dec']=p.dec.deg
        v=w.get(r.suffix)
        if v and v[-2] and v[-1]:
            h.at[j,'alias_list']+='|'+v[-3]
            if str(h.at[j,'ra']):
                if SkyCoord(float(v[-2]),float(v[-1]),unit='deg').separation(SkyCoord(float(h.at[j,'ra']),float(h.at[j,'dec']),unit='deg')).arcsec>3:h.at[j,'position_conflict']=True
            else:h.at[j,'ra']=float(v[-2]);h.at[j,'dec']=float(v[-1]);h.at[j,'added_position']=True
    h=h.set_index('parent',drop=False)
    h['prior']=None
    use=h.ra.ne('')&h.dec.ne('')
    q=h[use].copy();q[['ra','dec']]=q[['ra','dec']].astype(float)
    h.loc[use,'prior']=veto(q)
    h['both']=(pd.to_numeric(h.g,errors='coerce')>=3)&(pd.to_numeric(h.r,errors='coerce')>=3)
    h['reason']=np.select([h.prior.eq(True),h.taxonomy_issue|h.position_conflict,~use,h.files.eq(0),h.files.gt(1),~h.both],['prior','conflict','missing_position','no_named_file','ambiguous_file','insufficient_gr'],'inspect')
    print(h.reason.value_counts());print(h[h.both][['suffix','reg_type','prior','g','r','labels']].to_string())
    table(h,'search')
    old=pd.read_csv(I/'exclusions.csv.gz')
    add=h.rename(columns={'alias_list':'seen'})[['ra','dec','parent','seen']].rename(columns={'seen':'aliases'})
    add['stage']='I follow-up';add['V11_eligible']=False
    table(add[~use],'alias_holds')
    pd.concat([old,add[use]],ignore_index=True).drop_duplicates().to_csv(D/'exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
if __name__=='__main__':main()
