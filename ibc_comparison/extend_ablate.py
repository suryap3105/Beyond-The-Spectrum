"""Paired fixed-arm ablation, holding the original queue and free-redshift corroboration fixed."""
from extend_decisions import *
from extend_policy import study
from extend_comparison import compare

def ablate():
    d,r=read()
    a=load_test('fixed',d.index)
    b=load_test('free',d.index)
    x=pd.read_parquet(OUT/'physical_base_fixed.parquet').loc[d.index]
    prior=model('fixed')[2]
    rows=[]
    q={}
    for tag in ARMS:
        if tag=='free':continue
        v=load_test(tag,d.index)
        z=x.copy()
        if tag=='no_flux':z=pd.read_parquet(OUT/'physical_base_plain.parquet').loc[d.index]
        if tag=='no_ia':z['ia_fit_cost']=np.inf
        dec=decide(r,v,b,z,prior)
        q[tag]=dec
        for key in ['queue_screen','queue_add','queue_strict','automatic']:
            rows.append(dict(arm=tag,policy=key,**decision(d,dec[key])))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'ablation.csv',index=False)
    print(df[df.policy.eq('queue_add')][['arm','tp','fp','retained','IIb','Ia','II_other']].to_string(index=False),flush=True)
    # Separate the incumbent vetoes from admission when varying the specialist.
    # Check shields against false rejections, without retraining on the evaluation cohort.
    choices={'base':q['fixed'].queue_add}
    for risk in ['ia_warning','iib_warning']:
        flags=pd.DataFrame({k:v[risk] for k,v in q.items()})
        for tag in flags:
            choices[risk+'_'+tag]=q['fixed'].queue_add&~(flags[tag]&r.panel_queue)
        for count in [1,2,3,4]:
            choices[risk+'_vote'+str(count)]=q['fixed'].queue_add&~((flags.sum(axis=1)>=count)&r.panel_queue)
    masks=pd.DataFrame(choices)
    masks.to_parquet(OUT/'alternate_vetoes.parquet')
    out=pd.DataFrame([dict(arm=name,**decision(d,k)) for name,k in masks.items()])
    out.to_csv(OUT/'alternate_vetoes.csv',index=False)
    print(out[['arm','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        ablate()
        compare()
        study()

