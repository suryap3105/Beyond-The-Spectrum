"""Maintain all denominators and a label-free future veto. Separate policy simulation from observed outcomes."""
from common_d import *
from scipy.stats import binomtest
def release():
    check('predictions');check('packet')
    h=dload('observations');v=dload('verified');w=dload('matches')
    labels=v.loc[h.index]
    y=labels.truth.map(B.codes).fillna(-1).to_numpy(int)
    # The frame is a catalogue draw. No label recovery weighting is claimed.
    dispositions=w[['parent','oid','stratum','probability','assigned','match','V11_eligible']].copy()
    for k in ['status','trigger','case','evidence','class_ok','spectral','training_allowed']:
        dispositions[k]=dispositions.oid.map(v[k])
    dispositions['result']=dispositions.status.fillna(dispositions.match)
    dispositions['training_allowed']=False
    save(dispositions,'flow')
    positions=df(R/'positions.csv.gz')
    a=positions[['ra','dec','parent']].copy()
    a['aliases']=a.parent+'|'+positions.alias_list.fillna('')
    a['origin']='registration'
    b=dload('counterparts');b['aliases']=b.index;b['origin']='counterpart'
    g=pd.concat([a,b[['ra','dec','aliases','origin']]],ignore_index=True)
    g['V11_eligible']=False;g.to_csv(R/'exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    sc=pd.read_csv(R/'schedules.csv')
    by={m:q.set_index('object_id').loc[h.index] for m,q in sc.groupby('mode')}
    forecasts=U.read(R/'calls.npz')
    sp=~h.quality.to_numpy();truth=y>=0
    output=[];routed=[];all_den=[];arm=[]
    for pol in POLS:
        p=dict(zip(MODES,forecasts[pol]))
        for mode in ['ordinary','guard','full']:
            z=p[mode];a=z.copy();a[~sp]=p['full'][~sp]
            routed.append(dict(policy=pol,mode=mode,**U.metric(y[truth],a[truth])))
            for j,group in [(sp,'sparse'),(np.ones(len(sp),bool),'combined')]:
                for evid,b in [('all_labeled',truth),('spectral',labels.spectral.to_numpy())]:
                    m=j&b;tp=sum(m&(y==2)&(z[:,3]==2));nt=sum(m&(y==2))
                    if not nt:continue
                    lo,hi=binomtest(int(tp),int(nt)).proportion_ci(.95)
                    output.append(dict(group=group,evidence=evid,policy=pol,mode=mode,Ibc=nt,TP=tp,lower=lo,upper=hi))
                assigned=j&h.assigned.eq(mode).values
                if mode!='full':
                    z0=by[mode].loc[assigned]
                    arm.append(dict(group=group,policy=pol,mode=mode,n=len(z0),pairs=sum(z0.paired),repeats=sum(z0.repeat),usable=sum(z0.usable),spent=sum(z0.spent),
                                    labeled=sum(assigned&truth),Ibc=sum(assigned&(y==2)),TP=sum(assigned&(y==2)&(z[:,3]==2)),FP=sum(assigned&truth&(y!=2)&(z[:,3]==2))))
            all_den.append(dict(policy=pol,mode=mode,draw=len(w),linked=len(v),observable=len(h),supported=sum(z[:,3]>=0),labeled=sum(truth),called=sum(z[:,3]==2),
                  confirmed_Ibc=sum(truth&(y==2)&(z[:,3]==2)),other_labeled=sum(truth&(y!=2)&(z[:,3]==2)),unverified_calls=sum(~truth&(z[:,3]==2))))
    for k,s in [('recall_intervals',output),('combined_routed',routed),('call_status',all_den),('assigned_arms',arm)]:
        pd.DataFrame(s).to_csv(R/(k+'.csv'),index=False)
    x=pd.DataFrame(index=h.index)
    x['parent']=h.parent;x['status']=h.status;x['class']=labels.truth;x['evidence']=labels.evidence;x['first_mjd']=h.trigger
    for m in MODES:
        x[m+'_visits']=by[m].spent;x[m+'_usable']=by[m].usable;x[m+'_repeat']=by[m].repeat;x[m+'_seconds']=by[m].seconds
        for pol in POLS:
            a=forecasts[pol][MODES.index(m)]
            x[m+'_'+pol+'_pIbc']=a[:,2];x[m+'_'+pol+'_decision']=a[:,3].astype(int)
    save(x,'parent_audit')
    x=x[(x['class']=='Ibc')&x.status.eq('sparse')];print(x[['parent','evidence','ordinary_repeat','guard_repeat','ordinary_conditional_decision','guard_conditional_decision','ordinary_bridge_decision','guard_bridge_decision']].to_string())
    print('Exclusions',len(g),'flow',dispositions.result.value_counts().to_dict())
    print('Routed',pd.DataFrame(routed)[['mode','policy','Ibc','TP','FP','AP','gates']].round(4).to_string(index=False))
if __name__=='__main__':release()
