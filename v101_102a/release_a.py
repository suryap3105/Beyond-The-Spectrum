"""Canonical development-only data products. Earlier screening tables include provisional rows."""
from features_a import *
def build():
    check('fit');check('cadence')
    a=new_data().join(df(R/'fields.csv'))
    a['eligibility']=np.where(~a.training_allowed,'exclude_prior_index',np.where(a.quality,'well_sensitivity','sparse_training'))
    a['V11_eligible']=False
    cols=['parent','ra','dec','ref_ra','ref_dec','sep','second_sep','alias_list','instrument','spec_id','type','truth',
          'trigger','year','field','observed','created','lag_spec','first_alert_receipt_mjd','classification_receipt_mjd',
          'MWEBV','quality','sparse','alias_overlap','master_match','eligibility','V11_eligible']
    a[cols].to_csv(R/'eligibility.csv')
    a=a[a.training_allowed].copy()
    a[cols].to_csv(R/'independent.csv')
    h=a[a.eligibility=='sparse_training'].copy()
    h[cols].to_csv(R/'sparse_training.csv')
    x=U.read(R/'features.npz')
    idx=pd.Index(x['ids']).get_indexer(h.index);assert (idx>=N).all()
    new=joblib.load(R/'new.joblib')
    arrays=dict(ids=h.index.to_numpy(str),parents=h.parent.to_numpy(str),truth=h.truth.to_numpy(str),types=h.type.to_numpy(str),
                original=x['x'][0,idx],recovered=x['x'][2,idx],peak_original=x['z'][0,idx],peak_recovered=x['z'][2,idx])
    for label in ['base','full','limits']:
        seq=[new['limits'][i] if label=='limits' else new['visits'][i][label] for i in h.index]
        arrays[label]=np.vstack(seq);arrays[label+'_offsets']=np.cumsum([0]+list(map(len,seq)))
    U.write(R/'sparse_training.npz',**arrays)
    # Historical source and receipt coverage. Match development identities before reading host columns.
    parents=history();old=parents[~parents.quality]
    v=df(R/'original_visits.csv').join(old[['source','truth','year']],validate='one_to_one')
    assert v.index.equals(old.index)
    hosts=df(U.U/'hosts.csv').reindex(old.index)
    v['host_available']=hosts.distance_available.eq(True)
    v['host_live']=hosts.live_eligible.eq(True)&hosts.association_receipt_mjd.notna()&v.host_available
    v['receipt_verified']=False
    v['changed']=v.new_det.add(v.new_forced)>0
    v['new_pair']=v.n0.eq(0)&v.n1.gt(0)
    v['new_repeat']=~v.repeat0&v.repeat1
    v.to_csv(R/'information.csv')
    rows=[]
    for group,z in [('all',v),*list(v.groupby('truth')),*list(v.groupby('source'))]:
        rows.append(dict(group=group,n=len(z),**{c:z[c].sum() for c in ['original','new_det','new_forced','new_forced_3sigma','changed','new_pair',
            'new_repeat','n0','nd','n1','repeat0','repeat1','well1','host_available','host_live']}))
    outputs(rows,'acquisition')
    print(pd.DataFrame(rows)[['group','n','changed','new_pair','new_repeat','well1','host_available','host_live']].to_string(index=False))
    print('Training',len(h),h.truth.value_counts().to_dict(),h.year.value_counts().to_dict(),flush=True)
    # The combined acquisition comparison is independent of the outcomes of all scheduling tests.
    f=df(R/'visit_design.csv')
    sp=old.truth.map(B.codes).values
    out=[];d=U.read(R/'visit_calls.npz')
    assert np.array_equal(d['ids'],old.index)
    for key in POL:
        for label1,label2 in [('same','color'),('same2','repeat2'),('one_color2','repeat2')]:
            j=f['first' if label1=='same' else 'second'].values
            for g,choose in [('all',j),('within3',j&(f.gap<=3).values&((f.gap2<=3).values if label1!='same' else True)),
                     ('BTSbot',j&old.source.eq('BTSbot').values),('ALeRCE',j&old.source.eq('ALeRCE').values),
                     ('before_extra',j&~v.changed.values)]:
                y=sp[choose];n=len(y)
                if not (y==2).any() or not (y!=2).any():continue
                a1=d[key+'__'+label1][choose];a2=d[key+'__'+label2][choose]
                m1=U.metric(y,a1);m2=U.metric(y,a2)
                out.append(dict(policy=key,reference=label1,added=label2,group=g,n=n,Ibc=sum(y==2),base_tp=m1['TP'],tp=m2['TP'],
                    base_fp=m1['FP'],fp=m2['FP'],base_AP=m1['AP'],AP=m2['AP'],change=m2['AP']-m1['AP']))
    outputs(out,'visit_sensitivity')
    print('Verified release eligibility',len(a),len(h))
if __name__=='__main__':build()
