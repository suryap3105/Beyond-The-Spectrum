"""Acquisition controls. Equal maximum attempts, realized counts and unsupported objects are explicit."""
from measure_b import *
def adaptive(a):
    # Exploratory: accept either anchor filter and reserve later opportunities after a first pair.
    ix=[0];when=None
    for i in range(1,len(a)):
        t=a[i,0]
        if len(ix)>=7:break
        if when is not None and t-when<5:continue
        ix.append(i)
        if when is None and t-a[0,0]<=30:
            z=a[ix];p=V.pairs(z[np.isfinite(z[:,2])],0)
            if len(p):when=a[0,0]+p[0,0]
    return np.array(ix,int)
def extra():
    curves=joblib.load(R/'histories.joblib')
    h=F.history();loc=np.flatnonzero(~h.quality)
    lim=joblib.load(U.U/'limits.joblib')
    rows=[];x=np.full((len(loc),121),np.nan,'f4');z=np.full((len(loc),69),np.nan,'f4')
    v=U.read(R/'inputs.npz')
    for i,j in enumerate(loc):
        oid=h.index[j];e=h.MWEBV.iloc[j];a=curves[oid]['events']
        ix=adaptive(a)
        d,row=summarize(oid,'reserve',a,ix,[],e);rows.append(row)
        if row['usable']:
            if np.array_equal(ix,np.arange(min(len(a),7))):x[i],z[i]=v['x_ordinary'][i],v['z_ordinary'][i]
            else:x[i],z[i]=G.vec(d,lim[j],e)
    pd.DataFrame(rows).to_csv(R/'reserve.csv',index=False)
    out={n+'__reserve':np.tile([np.nan,np.nan,np.nan,-1.],(len(loc),1)) for n in POLS}
    for k in range(5):
        j=(h.fold.to_numpy()[loc]==k)&np.array([row['usable'] for row in rows])
        for n,p in G.frozen(k,x[j],z[j]).items():out[n+'__reserve'][j]=p
    U.write(R/'reserve.npz',ids=h.index[loc].to_numpy(str),x=x,z=z,**out)
def analyse():
    h=F.history();h=h[~h.quality]
    y=h.truth.map(B.codes).to_numpy(int)
    p=U.read(R/'schedule_calls.npz');ex=U.read(R/'reserve.npz')
    assert np.array_equal(p.pop('ids'),h.index) and np.array_equal(ex.pop('ids'),h.index)
    p.update({n:arr for n,arr in ex.items() if n.endswith('__reserve')})
    frame=pd.concat([pd.read_csv(R/(name+'.csv')) for name in ['schedules','reserve']])
    info={n:t.set_index('object_id').loc[h.index] for n,t in frame.groupby('mode')}
    modes=MODES+['reserve']
    rows=[];bounds=[];attr=[]
    common=np.all([info[m].usable for m in modes],axis=0)
    spent=np.all([info[m].spent.eq(6) for m in modes],axis=0)
    assert common.sum()>0
    for mode in modes:
        t=info[mode]
        for name,j in [('all',np.ones(len(h),bool)),('Ibc',y==2)]:
            u=t[j]
            attr.append(dict(mode=mode,group=name,n=len(u),visits=u.spent.sum(),using_six=u.spent.eq(6).sum(),limits=u.limits.sum(),
                 usable=u.usable.sum(),paired=u.pairs.gt(0).sum(),repeated=u.repeat.sum(),paired_usable=(u.usable&u.pairs.gt(0)).sum(),
                 attempted=u.companions.gt(0).sum() if mode in ['one','repeat'] else None,
                 attempted_twice=u.companions.gt(1).sum() if mode in ['one','repeat'] else None))
    for pol in POLS:
        pred={k.split('__')[1]:v for k,v in p.items() if k.startswith(pol+'__')}
        for group,j in [('enrolled',np.ones(len(y),bool)),('common',common),('six_common',common&spent),
               ('BTSbot',common&h.source.eq('BTSbot').values),('ALeRCE',common&h.source.eq('ALeRCE').values),
               ('before2022',common&h.year.lt(2022).values),('since2022',common&h.year.ge(2022).values)]:
            if not (y[j]==2).any():continue
            for key,v in pred.items():
                rows.append(dict(group=group,policy=pol,mode=key,**U.metric(y[j],v[j])))
        for group,j,ks in [('common',common,['ordinary','single','spread','one','repeat','reserve']),
                ('common',common,['single','one','repeat']),('common',common,['one','repeat']),
                ('six_common',common&spent,['ordinary','repeat','reserve']),('six_common',common&spent,['single','one','repeat']),
                ('enrolled',np.ones(len(y),bool),['full','drb'])]:
            for v in U.H.draws(y,pred,j,group,ks,False):bounds.append(dict(policy=pol,**v))
    pd.DataFrame(rows).to_csv(R/'schedule_metrics.csv',index=False)
    pd.DataFrame(bounds).to_csv(R/'schedule_paired.csv',index=False)
    pd.DataFrame(attr).to_csv(R/'attempts.csv',index=False)
    print(pd.DataFrame(rows).query("group=='enrolled'")[['policy','mode','supported','TP','FP','AP','recall','low']].round(4).to_string(index=False),flush=True)
    print('Common support',sum(common),sum(common&(y==2)),'same spent',sum(common&spent),sum(common&spent&(y==2)))
if __name__=='__main__':
    extra();analyse()
