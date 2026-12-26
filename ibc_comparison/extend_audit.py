"""Independent identity and confusion-count regression checks of the saved historical outputs."""
import pandas as pd
import numpy as np
import json
from precision_metrics import baseline,decision
from extend_automatic import AutomaticCandidate
from extend_features import data,OUT
from early_physics import inputs
from extend_model import OLD
from threadpoolctl import threadpool_limits

def check():
    d=baseline()
    previous=pd.read_csv(OLD/'results.csv',index_col='parent').loc[d.index]
    b=pd.read_csv(OUT/'final.csv',index_col='parent').loc[d.index]
    assert b.index.is_unique and b.oid.is_unique and len(b)==2764
    assert b.y.equals(d.y) and b.preserve.equals(d.preserve)
    assert b.panel_queue.equals(previous.panel_queue)
    selected=b.queue_final
    positives=b.y.eq(1)
    assert selected[d.preserve].all() and selected[previous.panel_queue&positives].all()
    assert not (selected&~previous.panel_queue&~positives).any()
    details=decision(b,selected)
    assert details['target'] and details['tp']==70 and details['fp']==20
    err=pd.read_csv(OUT/'final_errors.csv',index_col='parent')
    assert set(err.index)==set(b.index[selected&~positives])
    cuts=['old_cut','panel_queue','queue_add','queue_add_multi','queue_primary','queue_stable','queue_final']
    rows=[]
    for name in cuts:
        for group,mask in [('all',b.n.gt(0)),('sparse',b.n.lt(14)),('dense',b.n.ge(14))]:
            rows.append(dict(arm=name,group=group,**decision(b[mask],b.loc[mask,name])))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'identity_audit.csv',index=False)
    print(df[['arm','group','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False),flush=True)
    auto=pd.read_csv(OUT/'no_queue_base.csv',index_col='parent').loc[b.index]
    assert auto.previous.equals(previous.automatic_panel) and auto.automatic.equals(b.automatic_final)
    p,c,f=data()
    _,_,u,early=inputs()
    host=pd.read_parquet(OLD/'host.parquet')
    ids=list(b.index[auto.previous.ne(auto.automatic_full)|auto.automatic_full.ne(auto.automatic_stable)])
    ids+=list(b.index[auto.automatic_full][:2])
    ids=list(dict.fromkeys(ids))
    raw=AutomaticCandidate().predict({k:c[k] for k in ids},p.loc[ids,['z','catalog','ext0','ext1']],u,early,host.loc[ids],f)
    for key in raw: np.testing.assert_array_equal(raw[key],auto.loc[ids,key])
    audit=dict(changed_or_control_raw_automatic=len(ids),additional=b.index[selected&~b.panel_queue].tolist(),
               removed=b.index[~selected&b.panel_queue].tolist(),
               remaining_by_species=err.species.value_counts().to_dict(),
               previous65_missing=b.index[~selected&d.preserve].tolist(),
               previous68_missing=b.index[~selected&b.panel_queue&positives].tolist(),
               added_false_positives=b.index[selected&~previous.panel_queue&~positives].tolist())
    (OUT/'identity_audit.json').write_text(json.dumps(audit,indent=2))
    print(audit)
if __name__=='__main__':
    with threadpool_limits(limits=1):check()

