"""Class-stratified paired parent bootstrap for all factor main effects and decision contrasts."""
from base_f import *
N=2000
M=['AP','low','recall','FPR','macro_F1','loss','balanced','ECE','loss_Ibc','recall_II']
def weights(y):
    rng=np.random.default_rng(20261217);u=np.ones((N+1,len(y)),np.int16)
    for i in range(3):
        j=np.flatnonzero(y==i)
        u[1:,j]=rng.multinomial(len(j),np.full(len(j),1/len(j)),size=N)
    return u
def distribution(y,w,count):
    ok=w[:,3]>=0;d=w[:,3].astype(int);p=w[:,2];t=y==2
    ix=np.flatnonzero(ok);ix=ix[np.argsort(-p[ix],kind='stable')];ends=np.r_[np.diff(p[ix])!=0,True]
    loss=np.zeros(len(y));loss[ok]=-np.log(w[ok,y[ok]].clip(1e-12))
    # Matrix of additive statistics for each parent.
    pieces=[ok,t&(d==2),~t&(d==2),loss]
    for j in range(3):
        a=y==j
        pieces.extend([a&(d==j),d==j,a&ok,a*loss])
    for bn in range(10):
        good=ok&(np.minimum(np.floor(np.nan_to_num(p)*10),9)==bn)
        pieces.append(np.where(good,t-p,0.))
    c=(count@np.column_stack(pieces)).T
    part=np.bincount(y)
    f1=np.mean([2*c[4+4*j]/(part[j]+c[5+4*j]) for j in range(3)],axis=0)
    bal=np.mean([c[7+4*j]/c[6+4*j] for j in range(3)],axis=0)
    ece=np.abs(c[16:]).sum(0)/c[0]
    curve=[]
    for j in range(0,len(count),64):
        b=count[j:j+64,ix]
        num=np.cumsum(b*t[ix],axis=1,dtype=np.int32)[:,ends]
        total=np.cumsum(b,axis=1,dtype=np.int32)[:,ends]
        prec=num/np.maximum(total,1);pos=num[:,-1:]
        ap0=(np.diff(num,axis=1,prepend=0)*prec).sum(1)/pos[:,0]
        lo=(num*((total-num)*50<=total[:,-1:]-pos)).max(1)/pos[:,0]
        curve.append(np.column_stack([ap0,lo]))
    return np.column_stack([np.vstack(curve),c[1]/part[2],c[2]/(len(y)-part[2]),f1,c[3]/c[0],bal,ece,c[15]/c[14],c[8]/part[1]])
def summary(a,tag,bag):
    for i,key in enumerate(M):
        q=.005 if key=='AP' else .025
        low0,hi=np.quantile(a[1:,i],[q,1-q])
        bag.append(dict(**tag,endpoint=key,delta=a[0,i],level=1-2*q,lo=low0,hi=hi))
def go():
    h,y,sp,ref=load();tab=pd.read_csv(P/'metrics.csv')
    contrasts=[];margins=[];slices=[]
    keys=['actual','recut',MAIN,'self1111','g111011','random1','uniform1','flatET0','tree_aware11','retain_Ia_net','retain_Ia_et','retain_Ia_aware','mean_net','mean_aware','main_half','main_trust','deweight_g111110']
    a=pd.read_csv(C/'schedules.csv',float_precision='round_trip')
    s=a[a['mode']=='guard'].set_index('object_id').loc[h.index[sp]]
    f=pd.read_csv(ROOT/'v101s/results/parents.csv',index_col=0).reindex(h.index[sp])
    events=pd.read_csv(C/'timed_events.csv');tr=events[events['index']==0].set_index('object_id').reindex(h.index[sp]);f['field']=f.field.fillna(tr.field_irsa).fillna(tr.field_fink)
    part=h[sp]
    strata={'source':part.source.to_numpy(),'epoch':np.where(part.year<2021,'before_2021','2021_on'),
        'zone':(part.ra.to_numpy()//90).astype(int),'field':f.field.fillna(-1).to_numpy(),
        'color':np.where(s['repeat'],'repeat',np.where(s.paired,'pair','none')),'fold':part.fold.to_numpy()}
    for group,mask in [('sparse',sp),('combined',np.ones(len(y),bool))]:
        counts=weights(y[mask])
        for rule in ['pooled','sparse']:
            cache={};bundle=np.load(P/(rule+'_oof.npz'))
            assert np.array_equal(h.index,bundle['ids'])
            frame=tab[(tab.cut_rule==rule)&(tab.group==group)].set_index('key')
            use=keys if group=='sparse' else ['actual','recut',MAIN,'self1111','retain_Ia_net','main_trust']
            tags=sorted(set(use+trial_names())) if group=='sparse' and rule=='pooled' else use
            for key in tags:
                v=bundle[key][mask];d=distribution(y[mask],v,counts)
                np.testing.assert_allclose(d[0],frame.loc[key,M].to_numpy(float),atol=1e-8)
                cache[key]=d
                if group=='sparse' and key in use:
                    for part_name,levels in strata.items():
                        for val in np.unique(levels):
                            sl=levels==val;good=sl&(v[:,3]>=0);t=y[sp]==2
                            if part_name=='field' and not (t&sl).any():continue
                            slices.append(dict(rule=rule,key=key,group=part_name,value=val,enrolled=sl.sum(),Ibc=sum(sl&t),scored=good.sum(),
                                TP=sum(sl&t&(v[:,3]==2)),FP=sum(sl&~t&(v[:,3]==2)),AP=ap(t[good],v[good,2]) if len(np.unique(t[good]))==2 else np.nan))
            for refname in ['actual','recut','self1111',MAIN]:
                for key in use:
                    if refname==key:continue
                    summary(cache[key]-cache[refname],dict(rule=rule,group=group,reference=refname,key=key),contrasts)
            if group=='sparse' and rule=='pooled':
                arms=trial_names()
                for j,fact in enumerate(['class_channels','repeat_change','phase','uncertainty','balance','temperature']):
                    a=sum((1 if key[j+1]=='1' else -1)*cache[key] for key in arms)/32
                    summary(a,dict(factor=fact),margins)
            print('Checked intervals',group,rule,len(tags),flush=True)
    save(contrasts,'paired');save(slices,'subgroups')
    q=save(margins,'main_intervals')
    print(q[q.endpoint.isin(['AP','low'])].round(4).to_string(index=False))
if __name__=='__main__':go()
