"""Cost ledger with independently observed on-sky integration, in seconds. No imputation."""
from archive_d import *
def run():
    rows=[]
    for f in sorted((S/'exposures').glob('t*.gz')):
        raw=gzip.decompress(f.read_bytes())
        a=pd.read_csv(io.BytesIO(raw[raw.rfind(b'|')+1:]),sep=r'\s+',names=['jd','sec','field','filter','expid'])
        assert len(a)==int(re.search(rb'RowsRetrieved\s*=\s*(\d+)',raw).group(1))
        rows.append(a)
    t=pd.concat(rows).drop_duplicates().sort_values('jd').reset_index(drop=True)
    assert t['filter'].isin(['zg','zr']).all() and t.sec.gt(0).all()
    t['mjd']=t.jd-2400000.5
    e=pd.read_csv(R/'events.csv',float_precision='round_trip')
    e['matches']=0
    for band in [0,1]:
        v=t[t['filter']==['zg','zr'][band]]
        dates=v.mjd.to_numpy()
        j=e.index[e.band.eq(band)];m=e.loc[j,'mjd'].to_numpy()
        l=np.searchsorted(dates,m-2/86400);u=np.searchsorted(dates,m+2/86400,'right')
        e.loc[j,'matches']=u-l
        k=j[u-l==1];x=v.iloc[l[u-l==1]]
        for key in ['expid','field','sec','mjd']:e.loc[k,key+'_irsa']=x[key].to_numpy()
    e['offset_s']=(e.mjd-e.mjd_irsa)*86400
    a=e.sec_irsa.notna();b=e.seconds_fink.gt(0)
    conflict=(a&b&(abs(e.sec_irsa-e.seconds_fink)>.01))|(a&e.field_fink.gt(0)&e.field_irsa.ne(e.field_fink))|e.matches.gt(1)
    e['evidence']=np.select([conflict,a&b,a,b],['conflict','both','IRSA','Fink'],default='missing')
    e['cost']=e.sec_irsa.fillna(e.seconds_fink.where(b)).mask(conflict)
    e['duplicate']=e.expid_irsa.notna()&e.duplicated(['object_id','expid_irsa'],keep=False)
    e.to_csv(R/'timed_events.csv',index=False)
    print(len(t),t.mjd.min(),t.mjd.max(),e.duplicate.sum(),flush=True)
    print(pd.crosstab(e.origin,e.evidence),e.cost.value_counts(dropna=False).head(12),flush=True)
if __name__=='__main__':run()
