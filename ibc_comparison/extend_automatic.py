"""Control for dependence on the retrospectively selected historical queue."""
from extend_final import check_views, panels, inference, cached, TAGS, data, OUT, read, decision
from extend_features import thin
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

def automatic_input(old):
    # No access to original admissions. Both entry routes are automatic.
    names=['automatic_panel','automatic_panel_recovery','auto_score','shock',
           'ia_log_odds','expert_fixed','expert_free']
    r=old[names].copy()
    r['panel_queue']=r.automatic_panel
    r['panel_recovery']=r.automatic_panel_recovery
    r['panel_union']=r.automatic_panel|r.automatic_panel_recovery
    return r

def automatic(old,s,x,visits,info,aux,cache_tag=None):
    r=automatic_input(old)
    q=check_views(panels(r,s,x),r,visits,info,aux,x,cache_tag)
    return q[['automatic','queue_add','queue_stable','queue_final','queue_max']].rename(
        columns={'queue_add':'automatic_add','queue_stable':'automatic_stable',
                 'queue_final':'automatic_full','queue_max':'automatic_wide'})

class AutomaticCandidate:
    def predict(self,visits,info,limits=None,previous_flux=None,host=None,extended_flux=None):
        with threadpool_limits(limits=1):
            flux=(previous_flux or {}) if extended_flux is None else extended_flux
            old,s,x=inference(visits,info,limits or {},previous_flux or {},host,flux,TAGS,None,all_tables=True)
            return automatic(old,s,x,visits,info.loc[old.index],flux)

def benchmark():
    p,c,f=data()
    rows=[]
    for panel in ['base','original_input','thin']:
        d,r=read(panel)
        tag='thin' if panel=='thin' else 'base'
        info=p.loc[d.index,['ext0','ext1','z','catalog']]
        if panel=='original_input':info=info.drop(columns='catalog')
        visits=c if tag=='base' else {k:thin(c[k],k) for k in d.index}
        s,x=cached(d,TAGS,panel,all_tables=True)
        q=automatic(r,s,x,visits,info,f,tag)
        q['previous']=r.automatic_panel
        for mode in ['fixed','free']:
            q[mode+'_alone']=s[mode].cost>1.
        q.to_csv(OUT/f'no_queue_{panel}.csv')
        for name,flag in q.items():
            rows.append(dict(panel=panel,arm=name,**decision(d,flag)))
        print(panel,rows[-4],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'no_queue_metrics.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):benchmark()

