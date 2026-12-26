"""Timing factor contrasts on the 2 x 4 x 2 grid, paired across parents."""
from analyze_h import *
from inference_f import M
def run():
    h,Y,sp,ref=load();y=Y[sp];a=np.load(D/'timing.npz')
    w=weights(y);frame=csv('timing_metrics').query("group=='sparse'").set_index('key')
    all_scores={};dif=[];factors=[]
    for arm in POL[1:]:
        dist=distribution(y,a[arm],w)
        frame.loc[arm,'recall_II']=sum((a[arm][:,3]==1)&(y==1))/sum(y==1)
        np.testing.assert_allclose(dist[0],frame.loc[arm,M].to_numpy(float),atol=1.e-8)
        all_scores[arm]=dist
    for name,index in [('duplicate',lambda k:k[1]),('gap',lambda k:k[3:-2]),('complement',lambda k:k[-1])]:
        values=['5','3','7','10'] if name=='gap' else ['0','1']
        for i,key in enumerate(values):
            keys=[s for s in POL[1:] if index(s)==key]
            group=frame.loc[keys];avg=np.mean([all_scores[s] for s in keys],axis=0)
            if i==0:base=avg
            else:summary(avg-base,dict(factor=name,reference=values[0],level_name=key),dif)
            factors.append(dict(factor=name,value=key,comparisons=len(keys),**group[['supported','TP','FP','AP','low','macro_F1','loss','balanced','loss_Ibc']].mean().to_dict()))
    table(factors,'timing_factors');z=table(dif,'factor_intervals')
    print(z[z.endpoint.isin(['AP','recall'])].round(4).to_string(index=False),flush=True)
    checks=[]
    for name,ds in [('timing',csv('paired_timing')),('templates',csv('paired_transfer'))]:
        if name=='templates':ds=ds[ds.base=='frozen'];groups=['arm','key']
        else:groups=['key']
        for _,v in ds.groupby(groups):
            r=v.iloc[0];q=v.set_index('endpoint')
            test={}
            for j in ['AP','recall']:test[j+'_gain']=q.at[j,'delta']>=.01 and q.at[j,'lo']>0
            for j in ['AP','low']:test[j+'_safe']=q.at[j,'lo']>=-.01
            for j in ['loss','balanced','ECE']:test[j+'_safe']=q.at[j,'hi']<=(.01 if j=='ECE' else .025)
            checks.append(dict(study=name,arm=r.get('arm',''),key=r.key,reference=r.base,**test,passed=all(test.values())))
    df=table(checks,'paired_checks');assert not df.passed.any()
    print(len(df),'selected checks including controls')
if __name__=='__main__':run()
