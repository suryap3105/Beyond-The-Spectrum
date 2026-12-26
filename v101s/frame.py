"""Blind, field- and depth-resolved discovery frame before any reference label join."""
from shared import *
def main():
    src=S/'btsbot_alerts.csv.gz'
    assert B.sha(src)==(S/'btsbot.sha256').read_text()
    a=pd.read_csv(src,dtype={'candid':str},float_precision='round_trip')
    assert len(a)==409107 and a.objectId.nunique()==19547 and 'label' not in a
    print('Sign counts',a.isdiffpos.value_counts(dropna=False).to_dict(),flush=True)
    a['mjd']=a.jd-2400000.5
    latest=a.mjd.max();assert latest<B.DATE
    a=a.sort_values(['objectId','mjd','fid','candid'])
    idx=pd.Index(a.objectId.unique(),name="object_id")
    a['sign']=a.isdiffpos.astype(str).str.lower().map({'true':1,'t':1,'1':1,'false':-1,'f':-1,'0':-1,'-1':-1})
    assert a.sign.notna().all()
    a['flux']=a.sign*10**(.4*(27.5-a.magpsf));a['err']=abs(a.flux)*a.sigmapsf*np.log(10)*.4
    a['sn']=a.flux/a.err
    good=a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&a.programid.eq(1)&a.fid.isin([1,2])&np.isfinite(a[['ra','dec','mjd','flux','err']]).all(axis=1)
    head=a.drop_duplicates('objectId').set_index('objectId')
    trigger=a[good&a.sn.ge(3)].drop_duplicates('objectId').set_index('objectId')
    x=pd.DataFrame(index=idx)
    for c in ['ra','dec','field','diffmaglim','fwhm','ndethist','candid','jdstarthist']:x[c]=trigger[c].reindex(x.index).fillna(head[c])
    x['trigger']=trigger.mjd
    x['first_archived']=head.mjd
    x['history_start']=x.pop('jdstarthist')-2400000.5
    x['has_pretrigger_history']=(x.history_start<x.trigger-2/86400)
    x['last_archived']=a.groupby('objectId').mjd.max()
    x['raw_n']=a.groupby('objectId').size()
    x['archive_max']=latest
    x['position_receipt_mjd']=np.nan;x['first_alert_receipt_mjd']=np.nan
    x['year']=pd.to_datetime(x.trigger.fillna(x.first_archived),unit='D',origin='1858-11-17').dt.year
    x['depth_bin']=pd.cut(x.diffmaglim.where(x.diffmaglim.between(14,25)),[-np.inf,19,19.5,20,20.5,21,np.inf],labels=['lt19','19','19.5','20','20.5','ge21'],right=False).astype('object').fillna('missing')
    u=x.reindex(a.objectId)
    sep=3600*np.hypot(((a.ra.values-u.ra.values+180)%360-180)*np.cos(np.deg2rad(u.dec.values)),a.dec.values-u.dec.values)
    keep=good&(sep<=3)&(a.mjd.values>=u.trigger.values)&(a.mjd.values<=u.trigger.values+90)
    v=a[keep].drop_duplicates(['objectId','candid']).copy()
    dt=v.groupby(['objectId','fid']).mjd.diff()
    v=v[dt.isna()|(dt>2/86400)].copy()
    v['band']=v.fid-1
    vals=v[['mjd','band','flux','err']].to_numpy(float)
    d={};summaries=[]
    for oid,ids in v.groupby('objectId',sort=False).indices.items():
        arr=np.ascontiguousarray(vals[ids],float)
        if not (arr[:,2]/arr[:,3]>=3).any():continue
        summaries.append(dict(object_id=oid,**cols(arr)))
        if B.usable(arr):d[oid]=arr
    x=x.join(pd.DataFrame(summaries).set_index("object_id"))
    x['quality']=x.quality.eq(True);x['usable']=x.usable.eq(True)
    x['med_depth']=v.diffmaglim.where(v.diffmaglim.between(14,25)).groupby(v.objectId).median()
    x['first_band']=trigger.fid
    assert len(x)==19547 and x.index.is_unique and set(x.index[x.usable])==set(d)
    assert x[['ra','dec']].notna().all().all()
    dump_frame(x,'frame.csv.gz')
    joblib.dump(d,R/'stream.joblib',compress=1)
    (R/'frame.sha256').write_text(B.sha(R/'frame.csv.gz'))
    print('Full cohort',len(x),'trigger',x.trigger.notna().sum(),'usable',len(d),'sparse',sum(x.usable&~x.quality),'fields',x.field.nunique(),flush=True)
if __name__=='__main__':main()
