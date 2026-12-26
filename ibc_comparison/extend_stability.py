"""Predictive stability across balanced, phase-independent visit subsets."""
from extend_context import *
from extend_features import one,data,prepare,EMPTY
from extend_replay import builder

def robust(visits,info,aux,ids):
    # Avoid IDs as random seeds. Keep the trigger, omit one of four successive visits,
    # then alternate two-visit gaps. Auxiliary visits are perturbed by the same cadence rules.
    inputs=[]
    keys=[]
    for k in ids:
        v=np.asarray(visits[k],float)
        v=v[np.argsort(v[:,0],kind='stable')]
        v=v[v[:,0]<=v[0,0]+90]
        f=prepare(v,np.asarray(aux.get(k,EMPTY),float))
        row=info.loc[k]
        ext=np.array([row.ext0,row.ext1])
        z=row.get('z',np.nan)
        if pd.isna(z):z=row.get('catalog',np.nan)
        if pd.isna(z):z=np.nan
        for step in (1,2):
            for j in range(4):
                selected=(np.arange(len(v))//step)%4!=j
                selected[0]=True
                u=f[(np.arange(len(f))//step)%4!=j]
                inputs.append(one(v[selected],ext,z,u))
                keys.append(k)
    if not inputs:return pd.DataFrame(index=info.index)
    x=pd.DataFrame(inputs)
    out={}
    p=model('fixed')[2]
    for tag in ['fixed','no_aug','no_ia']:
        pred=model(tag)[0].predict(x)
        for label,offset in zip(['Ia','II','IIb'],[.5*np.log(p[0]/p[3]),.5*np.log(p[1]/p[3]),0]):
            v=(pred[label]+offset).values.reshape(-1,8)
            out[tag+'_'+label]=np.mean(v>0,axis=1)
    return pd.DataFrame(out,index=ids).reindex(info.index)

def panels(old,s,x):
    q,knee,line=initial(old,s,x)
    q['knee']=knee
    q['line']=line
    primary=~(knee|line)
    q['automatic_physical']=old.automatic_panel&primary
    if 'panel_queue' in old:
        for src,target in [('queue_add_multi','primary'),('queue_strict_multi','plus'),('queue_extended_multi','wide')]:
            q['queue_'+target]=q[src]&(~old.panel_queue|primary)
    return q

def warnings(v):
    out={}
    for name in ['fixed','no_aug','no_ia']:
        for label in ['Ia','II','IIb']:
            for n in [6,7,8]:
                out[f'{name}_{label}_{n}']=v[name+'_'+label].ge(n/8)
    return pd.DataFrame(out,index=v.index)

def run():
    d,r=read()
    s,x=prior_scores(d.index)
    q=panels(r,s,x)
    p,c,f=data()
    m=q.queue_wide|q.queue_primary|q.automatic_physical
    v=robust(c,p.loc[d.index],f,list(d.index[m]))
    v.to_parquet(OUT/'stability.parquet')
    w=warnings(v)
    rows=[]
    for name,flag in w.items():
        rows.append(dict(arm=name,**decision(d,q.queue_primary&~(flag&r.panel_queue))))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'stability.csv',index=False)
    print(t[['arm','tp','fp','retained','IIb','Ia','II_other']].to_string(index=False),flush=True)
    print('Automatic diagnostic',decision(d,q.automatic_physical),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
