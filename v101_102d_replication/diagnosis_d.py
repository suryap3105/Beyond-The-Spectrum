"""Post-lock diagnostics on fixed rotations. No policy, threshold or sample is selected."""
from common_d import *
from scipy.stats import binomtest
def run():
    check('predictions')
    x=U.read(R/'features.npz');p=U.read(R/'calls.npz');h=dload('observations')
    assert np.array_equal(h.index,x['ids'])
    a=dload('verified').loc[h.index];y=a.truth.map(B.codes).fillna(-1).to_numpy(int)
    sp=h.status.eq('sparse').to_numpy()
    t=pd.read_csv(R/'schedules.csv')
    cases=[];rows=[];tables=[]
    for m in ['ordinary','guard','full']:
        i=MODES.index(m);mask=(y>=0)&sp&(p[POLS[0]][i,:,3]>=0)
        s=t[t['mode']==m].set_index('object_id').loc[h.index]
        for k in range(5):
            with np.load(U.F/f'fold{k:02}.npz') as store:
                cut={key:v for key,v in zip(store['keys'],store['cutoffs'])}
            q=G.frozen(k,x['x'][i,mask],x['z'][i,mask])
            for pol,v in q.items():
                c=float(cut[pol]);j=x['fold'][mask]==k
                np.testing.assert_allclose(v[j],p[pol][i,mask][j],atol=1e-9,rtol=0)
                d=U.metric(y[mask],v)
                tables.append(dict(policy=pol,mode=m,fold=k,cutoff=c,closed=c>1,**d))
                for l in np.flatnonzero(y[mask]==2):
                    ix=np.flatnonzero(mask)[l];w=s.iloc[ix]
                    cases.append(dict(object_id=h.index[ix],parent=h.parent.iloc[ix],mode=m,policy=pol,fold=k,assigned=bool(j[l]),
                        selected=w.selected,repeated=w['repeat'],paired=w.paired,cutoff=c,closed=c>1,
                        p_Ibc=v[l,2],rank=1+int(sum(v[:,2]>v[l,2])),top_class=int(np.argmax(v[l,:3])),decision=v[l,3]))
        for pol in POLS:
            v=p[pol][i];pos=(y==2);classified=v[:,3]>=0
            for name,group in [('sparse',sp),('combined',np.ones(len(h),bool))]:
                z=group&classified;f=z&(v[:,3]==2);unk=z&(y<0);obs=z&(y>=0)
                rows.append(dict(group=name,mode=m,policy=pol,usable=sum(z),ibc=sum(group&pos),called=sum(f),unverified=sum(f&unk),
                   called_true=sum(f&pos),called_false=sum(f&obs&~pos),Ibc_top=sum(z&pos&(v[:,:3].argmax(axis=1)==2)),
                   repeat=sum(z&s.repeat.to_numpy()),repeated_verified=sum(obs&s.repeat.to_numpy()),confirmed=sum(obs),
                   closed_parents=sum(z&np.isin(x['fold'],[a['fold'] for a in tables if a['policy']==pol and a['mode']==m and a['closed']]))))
    for name,table in [('ibc_diagnosis',cases),('rotation_check',tables),('status_summary',rows)]:pd.DataFrame(table).to_csv(R/(name+'.csv'),index=False)
    a=pd.DataFrame(cases)
    assert a.repeated.dtype==bool and len(a)==90
    print(a[a.assigned& (a.policy=='conditional')][['parent','mode','fold','selected','cutoff','p_Ibc','rank','decision']].round(4).to_string(index=False))
    print(pd.DataFrame(tables).groupby(['mode','policy'])[['TP','FP','closed']].sum().to_string())
    print(pd.DataFrame(rows).query("group=='sparse'")[['mode','policy','called','unverified','called_true','Ibc_top','closed_parents']].to_string(index=False))
if __name__=='__main__':run()
