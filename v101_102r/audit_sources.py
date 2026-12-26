"""Survey denominators, probability provenance, coverage support and newly detected conflicts."""
from measure import *
def main():
    h=read()
    parents,old=history()
    b=pd.read_csv(B.S/'bts_screen.csv',index_col=0)
    raw=pd.read_csv(S/'frame.csv',index_col=0)
    requests=pd.read_csv(R/"control_screen.csv",index_col=0)
    b['era']=pd.to_datetime(b.peak,unit='D',origin='1858-11-17',errors='coerce').dt.year
    b['v97']=B.veto(b,old)
    b['in_master']=b.index.isin(parents.index)
    b['in_draw_frame']=b.index.isin(raw.index)
    b['draw_eligible']=b.index.isin(raw.index[raw.eligible_control])
    b['draw_requested']=b.index.isin(requests.index)
    b['draw_admitted']=b.index.isin(requests.index[requests.reason=='admitted'])
    b['clean_in_fit']=b.index.isin(h.index[h.clean])
    b['retained_id']=b.index.isin(h.index[h.clean&h.original])
    b['quarantined_id']=b.index.isin(h.index[h.conflict])
    b['n']=1
    f="n primary_match protected other_archive ambiguous v97 in_master eligible in_draw_frame draw_eligible draw_requested draw_admitted clean_in_fit retained_id quarantined_id".split()
    b.groupby(['era','truth'],dropna=False)[f].sum().reset_index().to_csv(R/'sampling_frame.csv',index=False)
    assert b.draw_requested.sum()==len(requests)
    # Check actual request probability within each eligible stratum.
    a=raw.query('eligible_control').copy()
    for _,g in a.groupby(['period','truth']):
        assert np.allclose(g.request_probability,g.request.mean())
    a['usable']=a.index.isin(h.index[h.source=='random'])
    a.groupby(['period','truth']).agg(eligible=('parent','size'),requested=('request','sum'),
            usable=('usable','sum'),probability=('request_probability','first')).reset_index().to_csv(R/'requests.csv',index=False)
    dates=h.copy()
    listed=pd.to_datetime(dates.spectrum_record,utc=True,errors='coerce')
    dates['catalogue_record_mjd']=(listed-pd.Timestamp("1858-11-17",tz='UTC')).dt.total_seconds()/86400.
    dates['label_before_first_retained_visit']=dates.label_available_mjd.lt(dates.first_visit)
    dates['first_public_bound']=np.where(dates.source.isin(['release','registry']),dates.label_available_mjd,np.nan)
    dates['selection_known']=dates.request_probability.notna()
    dates['receipt_documented']=dates.host_receipt.notna()|dates.redshift_receipt.notna()
    dates['discovery_receipt_mjd']=np.nan
    dates['original_survey_probability']=np.nan
    dates['source_link']=dates.source.map(dict(release='https://zenodo.org/records/10798425',
         spectra='sources/wise.csv',secondary='sources/records.json',random='sources/wise.csv',registry='../v101/reports.csv'))
    dates.to_csv(R/'timing.csv')
    assert not dates.receipt_documented.any()
    z=h[h.clean].copy()
    z['available_z']=z.snapshot_z.gt(0)
    z['missing_z']=~z.available_z
    z['no_host']=~z.has_host
    z['no_context']=~z.has_proxy
    z['nt']=pd.cut(z.nights,bins=[0,5,10,20,100000],labels=['2–5','6–10','11–20','21+'])
    z.groupby(['source','truth','Q_D','nt'],observed=True).agg(n=('parent','size'),unknown_z=('missing_z','sum'),
            no_host=('no_host','sum'),no_neighbour=('no_context','sum'),z_bound_by90=('z_by90','sum'),
            public_proxy_by90=('proxy_by90','sum')).reset_index().to_csv(R/'overlap.csv',index=False)
    # Identify the cause for every new quarantine.
    w=pd.read_csv(S/'wise.csv',skipinitialspace=True,low_memory=False)
    w['parent']=w['IAU name'].str.replace(r'^(SN|AT)\s*','',regex=True)
    w=w[(w.Public=='Y')&(w['Spec. type']=='Object')].copy()
    sub=h[h.conflict].copy()
    t=w.merge(sub.reset_index(),on='parent')
    t['angle']=np.linalg.norm(B.sky(t)-B.sky(t.assign(ra=t['Obj. RA'],dec=t['Obj. DEC'])),axis=1)*206264.806
    v=[]
    for oid,row in sub.iterrows():
        part=t[t.object_id==oid]
        v.append(dict(object_id=oid,parent=row.parent,truth=row.truth,prior=row.subtype,
            spectral_types="|".join(sorted(set(part["Obj. Type"].dropna()))),separation_max=part.angle.max()))
    a=pd.DataFrame(v).set_index('object_id')
    for k in ['training','tests']:
        a[k]=pd.read_csv(S/(k+'.csv'),index_col=0).iloc[:,0].reindex(a.index)
    a.to_csv(R/'conflicts.csv')
    print('BTS denominator',len(b),'identity-distinct candidates',len(raw),'draw',len(requests),'usable',b.draw_admitted.sum(),'quarantined rows',a.shape[0])
    print('Chronology flag',dates[dates.clean].label_before_first_retained_visit.sum(),'historical parents')
    print('Redshift bound by 90 days among clean Ibc',sum(z.z_by90&(z.truth=='Ibc')))
if __name__=='__main__':main()
