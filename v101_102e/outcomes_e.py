"""Separate classification reports, metadata, log corroboration and unavailable outcomes."""
from base_e import *
from review_e import log,bts
def date(s):return (pd.to_datetime(s,format='mixed',utc=True)-pd.Timestamp('1858-11-17',tz='UTC')).dt.total_seconds()/86400
def reconcile():
    check('histories')
    h=read('coverage');a=pd.DataFrame(json.loads((P/'report_facts.json').read_text())).set_index('object_id')
    assert a.index.is_unique and a.spectrum_id.is_unique and a.parent.is_unique
    assert (h.loc[a.index].parent==a.parent).all() and (h.loc[a.index].type==a.type).all()
    assert a.instrument.notna().all() and a.url.str.startswith('https://www.').all()
    h=h.join(a.drop(columns=['parent','type']))
    h['obs']=date(h.spectrum);h['public_bound']=date(h.reported)
    h['dated_spec']=(h.obs-h.trigger).between(0,180)&h.public_bound.ge(h.obs)&(h.public_bound-h.trigger).between(0,181)&h.public_bound.le(END)
    l=log(2026);l['end']=date(l.date)+1;l=l[l.parent.isin(h.parent)]
    l.to_csv(R/'dated_log.csv',index=False)
    b=bts(2026);b=b[b.ZTFID.isin(h.index)|b.parent.isin(h.parent)]
    b[['ZTFID','parent','type','peak']].to_csv(R/'bts_check.csv',index=False)
    checks=[]
    for k,r in h.iterrows():
        logs=l[l.parent==r.parent];m=b[(b.ZTFID==k)|(b.parent==r.parent)]
        alias=any((m.ZTFID!=k)|(m.parent!=r.parent))
        kinds=set(logs.type.dropna())|set(m.type.dropna())-{'-',''}
        conflicts=[s for s in kinds if family(norm(s)) != r.candidate_class and s not in ('SN','SN SN')]
        logok=logs[logs.type.map(norm)==norm(r.type)]
        ok=not logok.empty and 0<=logok.end.min()-r.trigger<=181 and logok.end.min()<=END
        usable=r.status in ['sparse','well']
        e='none'
        if not usable:e='no_eligible_history'
        elif alias or conflicts:e='review'
        elif r.dated_spec:e=r.source
        elif ok:e='registry_and_log'
        elif any(m.type.fillna('').map(norm)==norm(r.type)):e='undated_BTS'
        checks.append([k,e,'|'.join(sorted(kinds)),logok.end.min(),alias,'|'.join(conflicts)])
    j=pd.DataFrame(checks,columns=['object_id','evidence','types','log_bound','identity_conflict','conflicts']).set_index('object_id')
    h=h.join(j);h['supported']=h.evidence.isin(['TNS_report','WISeREP_spectrum_metadata','registry_and_log'])
    h['spectral_report']=h.evidence.eq('TNS_report');h['reference_class']=h.candidate_class.where(h.supported)
    h['independent_adjudication']=False;h['V11_eligible']=False;h['used_in_fit']=False
    h['registry_url']='https://www.wis-tns.org/object/'+h.parent
    output(h,'evidence')
    t=h[h.supported]
    for role_name in ['train','cal','cut','test']:
        w=t[t.role==role_name];output(w,'reserve_'+role_name)
    v=pd.read_csv(R/'schedules.csv')
    u=v.join(h[['role','status','reference_class','evidence','candidate_class']],on='object_id')
    counts=[]
    for group,j in [('sparse',u.status.eq('sparse')),('all',u.status.isin(['sparse','well'])),('supported_Ibc',u.reference_class.eq('Ibc') & u.status.eq('sparse')),('report_Ibc',u.evidence.eq('TNS_report')&u.reference_class.eq('Ibc') & u.status.eq('sparse'))]:
        for k,w in u[j].groupby('mode'):
            counts.append(dict(group=group,mode=k,n=len(w),usable=sum(w.usable),repeated=sum(w['repeat']),precise=sum(w.precise_repeat),spent=sum(w.spent)))
    pd.DataFrame(counts).to_csv(R/'coverage_effects.csv',index=False)
    print(pd.crosstab(h.candidate_class,h.evidence).to_string(),flush=True)
    print(h[h.candidate_class=='Ibc'][['parent','status','role','evidence','conflicts']].to_string(),flush=True)
    print(pd.crosstab(t[t.reference_class=='Ibc'].status,t[t.reference_class=='Ibc'].role))
    # Exclude original intake AND corrected intake, all aliases and all broker counterparts in later stages.
    z=[]
    for stem in ('','merged/'):
        x=read(stem+'frame');x['aliases']=x.parent+'|'+x.alias_list.fillna('');z.append(x[['ra','dec','aliases']])
        x=read(stem+'counterparts');x['aliases']=x.index;z.append(x[['ra','dec','aliases']])
    g=pd.concat(z,ignore_index=True).drop_duplicates()
    g['V11_eligible']=False;g.to_csv(R/'exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
if __name__=='__main__':reconcile()
