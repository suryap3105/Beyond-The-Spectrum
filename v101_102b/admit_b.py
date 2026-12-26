"""Separate temporal evidence and photometry. Preserve every rejection."""
from fields_b import *
import visits_a as V,joblib
from log_b import logs
def evidence(x):
    l=logs()
    l.log_type=l.log_type.map(norm)
    types=l.groupby('parent').log_type.agg(set).to_dict()
    x['log_dispute']=[bool(types.get(r.parent,set())-{r.type}) for r in x.itertuples()]
    x['log_end']=x.parent.map(l.groupby('parent').log_mjd.min())
    x['log_valid']=x.log_end.notna()&~x.log_dispute
    x['catalogue_cut']=x.dated&x.tns_modified.le(60086)&x.tns_modified.ge(x.discovery)
    x['historical_evidence']=x.catalogue_cut|x.log_valid
    x['bound_mjd']=x.log_end.where(x.log_valid, np.nan)
    x.loc[x.catalogue_cut,'bound_mjd']=x.loc[x.catalogue_cut,'bound_mjd'].fillna(60087).clip(upper=60087)
    x['evidence']=np.select([x.catalogue_cut,x.log_valid&x.spec_id.notna(),x.log_valid,x.spec_id.notna()],['TNS_snapshot','log_and_spectrum','dated_log','later_snapshot'],default='undated')
    b=pd.read_csv(ROOT/'v101s/sources/additional/bts_all.csv',low_memory=False)
    b['parent']=b.IAUID.str.replace(r'^(?:AT|SN)\s*','',regex=True).str.lower()
    b['kind']=b.type.fillna('').str.strip().replace(B.CONTROL)
    b=b[b.parent.str.fullmatch(r'20\d\d[a-z]+',na=False)]
    pid=b.groupby('ZTFID').parent.agg(set).to_dict();aliases=b.groupby('parent').ZTFID.agg(set).to_dict()
    labels=b[b.kind.map(family).isin(B.CL)].groupby('parent').kind.agg(set).to_dict()
    x['bts_conflict']=[bool(pid.get(o,set())-{r.parent} or aliases.get(r.parent,set())-{o} or labels.get(r.parent,set())-{r.type}) for o,r in x.iterrows()]
    # Cross-check remaining earlier project study ledgers, including names not accepted in their original studies.
    old=set()
    for f in ['v101/results/broker_screen.csv','v101/sources/intake.csv','v101_102r/sources/frame.csv','v101/sources/bts_screen.csv']:
        t=df(ROOT/f)
        old.update(t.index);old.update(t.parent.dropna())
    x['other_index']=x.index.isin(old)|x.parent.isin(old)
    x['peer_close']=cKDTree(B.sky(x)).query(B.sky(x),k=2)[0][:,1]<=B.LIMIT
    x['alias_conflict']=False;by={}
    for oid,r in x.iterrows():
        for token in B.aliases(r.parent,oid,re.sub(r'\s{2,}','|',str(r.alias_list))):by.setdefault(token,set()).add(oid)
    for uu in by.values():
        if len(uu)>1:x.loc[list(uu),'alias_conflict']=True
    return x
def coverage(v,e):
    p=V.pairs(v,e)
    return (len(v),len(np.unique(v[:,1]))==2,len(p),len(p)>1 and np.ptp(p[:,0])>=5)
def build():
    x,a=data()
    x=evidence(x)
    t,d,f=V.catalogue(x,a)
    x['trigger']=t;x['year']=pd.to_datetime(x.trigger,origin='1858-11-17',unit='D').dt.year
    first=d[(d.mjd-d.oid.map(t)).abs()<1.e-7].drop_duplicates('oid')
    ref=pd.read_csv(R/'references.csv')
    joined=first.merge(ref,on=['oid','fid','rfid'])
    x['field']=joined.groupby('oid').field.first().where(joined.groupby('oid').field.nunique()==1)
    x['first_band']=first.set_index('oid').fid.map({1:'g',2:'r'})
    x['first_mag']=first.set_index('oid').magpsf
    det={k:V.matrix(g) for k,g in d.groupby('oid')};forced={k:V.matrix(g) for k,g in f.groupby('oid')}
    limits=V.limits(a,t)
    curves={};rows=[];pairs=[];ph=[]
    for oid,r in x.iterrows():
        w=det.get(oid,np.empty((0,4)))
        added=V.unique(w,forced.get(oid,np.empty((0,4))))
        full=V.merge(w,added)
        curves[oid]=dict(base=w,full=full,limits=limits.get(oid,np.empty((0,3))))
        row=dict(object_id=oid,usable=B.usable(w),quality=K.V.qd(w),extra=len(added))
        for name,u in [('base',w),('full',full)]:
            for k,val in zip(['n','both','pairs','repeat'],coverage(u,r.MWEBV)):row[name+'_'+k]=val
        for tt,b,flux,err in full:ph.append([oid,tt,int(b),flux,err,bool(len(added) and ((added[:,0]==tt)&(added[:,1]==b)).any())])
        for dt,c,err,night,gap in V.pairs(full,r.MWEBV):pairs.append([oid,dt,c,err,int(night),gap])
        rows.append(row)
    x=x.join(pd.DataFrame(rows).set_index('object_id'))
    x['sparse']=x.usable&~x.quality
    x['time_error']=(x.trigger>x.bound_mjd)|(x.catalogue_cut&(x.trigger>x.tns_modified))|(x.trigger>x.log_end)|(x.discovery.notna()&~(x.discovery-x.trigger).between(-60,60))|(x.spec_id.notna()&~(x.observed-x.trigger).between(0,180))|(x.log_valid&~(x.log_end-x.trigger).between(0,181))
    x['first_alert_receipt_mjd']=np.nan;x['classification_receipt_mjd']=np.nan
    x['V11_eligible']=False
    x['status']=np.select([x.other_index|x.peer_close|x.alias_conflict|x.block,x.trigger.isna(),x.trigger.add(90).gt(END),~x.usable,~x.truth.isin(B.CL),x.evidence_conflict|x.bts_conflict|x.log_dispute,x.time_error,~x.historical_evidence,x.quality],
        ['identity','no_trigger','censored','too_few_nights','unconfirmed','disputed','timing','undated','well'],default='sparse')
    x['initial_status']=x.status
    # 180 days applies to the dated spectrum. A later public entry can confirm the
    # archival type but is not a second spectrum. Keep these additions separate.
    x['report_lag']=x.log_end-x.trigger
    x['delayed']=x.status.eq('timing')&x.log_valid&x.report_lag.gt(181)&x.spec_id.notna()&(
        x.observed-x.trigger).between(0,180)&x.created.lt(END)&x.observed.le(x.created)&(
        x.discovery.isna()|(x.discovery-x.trigger).between(-60,60))&~x.catalogue_cut
    x.loc[x.delayed,'status']=np.where(x.loc[x.delayed,'quality'],'well','sparse')
    x.loc[x.delayed,'time_error']=False
    x['role']='excluded'
    x['rotation']=-1
    j=x.status.eq('sparse')
    # All accepted historical evidence belongs to the dated stratum. Never fit later-only types.
    index=x[j].sort_values(['delayed','truth','random']).groupby(['delayed','truth']).cumcount()%5
    x.loc[index.index,'rotation']=index
    x.loc[index.index,'role']=index.map({0:'test',1:'cut',2:'cal',3:'train',4:'train'})
    x.loc[x.status.eq('well'),'role']='well_control'
    x['original_role']=x.role
    # Hold all reserved development test parents fixed. Spread the remaining coverage
    # strata deterministically across the three fitting roles, keeping role counts.
    for _,u in x[j&x.role.ne('test')].groupby(['delayed','truth']):
        order=u.assign(pair=u.full_pairs.gt(0)).sort_values(['full_repeat','pair','full_both','random'],ascending=[False,False,False,True])
        cnt=u.role.value_counts().to_dict()
        seq=[]
        while sum(cnt.values()):
            for role in ['train','cut','cal','train']:
                if cnt.get(role,0):
                    seq.append(role);cnt[role]-=1
        x.loc[order.index,'role']=seq
    assert x.role.eq('test').equals(x.original_role.eq('test'))
    x=x.rename(columns={'rotation':'initial_rotation'})
    cols=['parent','ra','dec','ref_ra','ref_dec','alias_list','sep','second','cohort','draw','decision','discovery','tns_modified','type','truth','evidence','historical_evidence','bound_mjd','spec_id','instrument','observed','created','objid','log_end','first_alert_receipt_mjd','classification_receipt_mjd','trigger','year','field','first_band','first_mag','MWEBV','quality','usable','sparse','base_n','base_both','base_pairs','base_repeat','extra','full_n','full_both','full_pairs','full_repeat','initial_rotation','original_role','role','delayed','status','V11_eligible']
    x.to_csv(R/'admission.csv')
    x.loc[j,cols].to_csv(R/'sparse.csv');x.loc[x.role=='train',cols].to_csv(R/'training.csv')
    x.loc[j&x.full_repeat,cols].to_csv(R/'repeated.csv')
    pd.DataFrame(ph,columns=['object_id','mjd','band','flux','error','forced']).to_csv(R/'photometry.csv',index=False)
    pd.DataFrame(pairs,columns=['object_id','delay','g_minus_r','sigma','night','g_time_minus_r']).to_csv(R/'colors.csv',index=False)
    joblib.dump(curves,R/'new.joblib',compress=1)
    print(pd.crosstab(x.status,x.truth.fillna('other')))
    print(x[j].groupby('truth')[['base_n','base_both','full_both','full_pairs','base_repeat','full_repeat','extra']].sum().to_string())
    print(pd.crosstab(x.role,x.truth.fillna('other')),flush=True)
if __name__=='__main__':build()
