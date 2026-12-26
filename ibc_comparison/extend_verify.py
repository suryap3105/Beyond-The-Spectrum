"""Replay the selected policies and verify object retention, ranking tradeoffs and training splits."""
from extend_decisions import *
from extend_features import data,EMPTY
from early_physics import inputs as previous_inputs
from extend_policy import read
from extend_model import objects
from sklearn.metrics import average_precision_score
import json

def verify():
    d,r=read()
    b=pd.read_csv(OUT/'results.csv',index_col='parent',float_precision='round_trip').loc[d.index]
    assert b.index.is_unique and (b.y==d.y).all()
    a=load_test('fixed',d.index)
    for flag in ['queue_add','queue_balance','queue_strict','queue_screen']:
        assert b.loc[d.preserve,flag].all() and b.loc[d.y.eq(1)&r.panel_queue,flag].all()
    k=b.queue_add
    print('prior 68 preserved',int((k&r.panel_queue)@d.y),flush=True)
    print('added',d.loc[k&~r.panel_queue,'label'].to_dict())
    print('removed',d.loc[~k&r.panel_queue,'label'].to_dict())
    left=b[k&d.y.eq(0)]
    print('remaining',left.label.value_counts().to_dict(),flush=True)
    p,c,f=data()
    _,_,u,previous=previous_inputs()
    host=pd.read_parquet(OLD/'host.parquet')
    prev=r.panel_queue
    visits=pd.read_parquet(OUT/'forced.parquet')
    left=left.assign(early_flux=left.index.isin(visits[visits.dt<0].parent),extra=left.index.isin(visits.parent))
    left.to_csv(OUT/'remaining.csv')
    ids=list(d.index[(prev!=k)|(b.queue_balance!=prev)|(r.automatic_panel!=b.automatic)|
                     (b.queue_strict!=k)|(b.queue_extended!=prev)])
    ids+=list(d.index[d.z.isna()&d.catalog.notna()][:1])+list(d.index[d.catalog.isna()][:1])
    ids+=list(d.index[d.n.lt(14)][:2])+list(d.index[d.index.isin(f)][:3])
    ids=list(dict.fromkeys(ids))
    # Fixed-score cap diagnostics are kept entirely separate from inference.
    rows=[]
    for tag,s in [('new_cost',a.cost),('previous_rank',r.auto_score),('joint',np.sqrt(r.auto_score*a.cost))]:
        for group,mask in [('all',d.n>0),('queue',k),('automatic',b.automatic)]:
            t=s.where(mask,0.)
            for limit in [20,25,30,36]:
                threshold=np.sort(t[d.y.eq(0)])[::-1][limit]
                flags=t>threshold
                rows.append(dict(rank=tag,subset=group,budget=limit,**decision(d,flags)))
    pd.DataFrame(rows).to_csv(OUT/'caps.csv',index=False)
    print('Checking raw replay',len(ids),flush=True)
    model_api=ExtendedCandidate()
    def raw(keys,queue):
        return model_api.predict({key:c[key] for key in keys},p.loc[keys,['z','catalog','ext0','ext1']],
                                 u,previous,host.loc[keys],f,queue)
    for keys in [ids,[ids[0]],[ids[-1]]]:
        pred=raw(keys,d.old_cut.loc[keys])
        for col in pred:
            np.testing.assert_allclose(pred[col],b.loc[keys,col],rtol=1.e-7,atol=1.e-8,err_msg=col)
    auto=raw([ids[0]],None)
    assert not auto.columns.str.startswith('queue').any()
    assert auto.automatic.iloc[0]==b.loc[ids[0],'automatic']
    print('Raw replay passed',flush=True)
    rows=[]
    for panel in ['base','thin','original_input']:
        _,old=read(panel)
        s,x=cached(d,['fixed','free'],panel)
        q=decide(old,s['fixed'],s['free'],x,model('fixed')[2])
        if panel=='base':
            for key in q:np.testing.assert_allclose(q[key],b[key],rtol=1e-9,atol=1.e-10)
        for key in ['panel_queue','automatic_panel','queue_add','queue_strict','queue_balance','queue_extended','automatic','automatic_more']:
            flag=q[key] if key in q else old[key]
            rows.append(dict(panel=panel,arm=key,**decision(d,flag)))
        print(panel,'ok',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'stress.csv',index=False)
    result={'raw_replay':len(ids),'score_replay':len(b),'retained_65':int(k@d.preserve.astype(int)),
            'retained_68':int((k&r.panel_queue)@d.y),'tp':int(d.y@k),'fp':int((1-d.y)@k)}
    (OUT/'verified.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':
    with threadpool_limits(limits=1):verify()

