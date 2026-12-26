from base import *
import pyarrow.parquet as pq
def angle(s,ra=False):
    d,m,b=map(float,s.strip().lstrip('+-').split(':'))
    return (d+m/60+b/3600)*(-1 if s.strip().startswith('-') else 1)*(15 if ra else 1)
def main():
    c=check('roster.py')
    h=c['archive']
    assert subprocess.check_output(['git','-C',str(T),'rev-parse','HEAD']).decode().strip()==h['gate_e']
    roles=pd.read_csv(pinned(T/'E/plan/roles.csv',h['roles']))
    roles=roles[roles.stage.isin(c['scope'].keys() & {'development','evaluation'})].copy()
    assert len(roles)==3688 and roles.year.max()==2023 and roles.manifest_row.max()==4303
    inputs=read(pinned(T/'E/plan/inputs.json',h['inputs']))
    proto=read(pinned(R/'protocol.json',inputs['protocol.json']))
    sources=read(pinned(R/'sources.json',inputs['sources.json']))
    assert proto['files']['features_90.parquet']==h['features90']
    for path,k in [('E_CONFIG.json','P0prime_config'),('E/fit/P0prime.joblib','P0prime'),('E/outer_scores/locked.parquet','gate_and_combined_archive')]:
        pinned(T/path,h[k])
    # R1 is sorted chronologically. Only the leading range through the last allowed row is requested.
    path=pinned(R/'parents.parquet',inputs['parents.parquet'])
    frame=next(pq.ParquetFile(path,pre_buffer=False).iter_batches(batch_size=int(roles.manifest_row.max()),
        columns=['parent','oid','source','start','role','survey','year'])).to_pandas(ignore_metadata=True)
    frame['manifest_row']=np.arange(1,len(frame)+1)
    a=roles.merge(frame,on=['manifest_row','year','survey'],how='left',validate='1:1')
    assert a.parent.notna().all() and set(a.role)=={'fit','inner','refit_only','outer'}
    assert a.role.eq('outer').equals(a.stage.eq('evaluation'))
    assert sha('\n'.join(a.loc[a.role.eq('outer'),'parent']).encode())=='f3e485d2dc19694fca2eebc821331d8915033e33d8a4f137aa161b4a19d25431'
    a['idx']=np.arange(len(a))
    a['ra']=np.nan
    a['dec']=np.nan
    for source in ['early','extended','supplement']:
        mask=a.survey.eq('ATLAS') if source=='early' else a.source.eq('supplemental peculiar') if source=='supplement' else a.survey.eq('ZTF')&a.source.ne('supplemental peculiar')
        ids=a.loc[mask,'parent'].tolist()
        if source=='supplement':
            path=BASE/'oanet_0.8/data/processed/bts.parquet'
            tab=pd.read_parquet(path,columns=['parent','oid','RA','Dec'],filters=[('parent','in',ids),('oid','in',a.loc[mask,'oid'].tolist())])
            tab['ra']=tab.RA.map(lambda x:angle(x,True))
            tab['dec']=tab.Dec.map(angle)
        else:
            name='ibc_comparison/'+source+'/objects.csv'
            tab=pd.read_csv(pinned(BASE/name,sources[name]),usecols=['parent','oid','ra','dec','survey'],float_precision='round_trip')
            tab=tab[tab.parent.isin(ids)&tab.survey.eq('ATLAS' if source=='early' else 'ZTF')]
        tab=tab.set_index('parent',verify_integrity=True).loc[ids]
        if source!='early':assert np.array_equal(tab.oid.values,a.loc[mask,'oid'].values)
        a.loc[mask,['ra','dec']]=tab[['ra','dec']].to_numpy()
        a.loc[mask,'position_source']=source
    allowed(a)
    assert a.duplicated(['ra','dec']).sum()==0
    feat=pd.read_parquet(R/'features_90.parquet',columns=['parent','peak','n'],filters=[('parent','in',a.parent.tolist())])
    if 'parent' in feat:feat=feat.set_index('parent')
    assert feat.index.is_unique and set(feat.index)==set(a.parent)
    a['apparent_peak']=a.parent.map(feat.peak)
    a['visits']=a.parent.map(feat.n)
    assert np.isfinite(a.apparent_peak).all()
    a['trigger_utc']=todate(a.start)
    a['deadline_utc']=a.trigger_utc+pd.Timedelta(days=90)
    for key,v in c['sources'].items():
        a[key+'_release']=v['release']
        a[key+'_prior']=a.trigger_utc.ge(pd.Timestamp(v['release'])+pd.Timedelta(days=1))
        a[key+'_overlap']=(a.trigger_utc-pd.Timedelta(days=365)<pd.Timestamp(v['last_image'])+pd.Timedelta(days=1))&(a.trigger_utc+pd.Timedelta(days=365)>=pd.Timestamp(v['first_image']))
    a['contamination']=a.SDSS_DR14_overlap|a.TwoMRS_overlap
    assert a.SDSS_DR14_prior.all()
    out=D/'eligibility'
    out.mkdir()
    a.to_parquet(out/'events.parquet',index=False)
    write(out/'query_positions.csv',a[['idx','ra','dec']])
    save(out/'freeze.json',dict(gate_E=h['gate_e'],P0prime=h['P0prime'],P0prime_config=h['P0prime_config'],
         frozen_decisions=h['gate_and_combined_archive'],r1_protocol=inputs['protocol.json'],r1_locked_receipt_hash=inputs['locked.parquet'],
         r1_thresholds=inputs['thresholds.json'],r1_weights={key:proto['files'][key] for key in ['final_baseline.pt','final_sparse.pt','final_90_free.joblib','final_90_known.joblib']},
         description='Recorded existing digests and pre-2024 archive. No inference or deserialization.'))
    seal(out,n=len(a),year_counts=a.year.value_counts().to_dict(),positions=sha(a[['parent','ra','dec']].to_csv(index=False).encode()))
    print('Identity and coordinate checks complete',len(a),'rows.')
if __name__=='__main__':main()
