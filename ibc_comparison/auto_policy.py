"""Automatic day-90 candidate selection. No queue, object names, labels or cohort ranks required."""
import numpy as np
import pandas as pd
from extend_stability import panels,robust,TAGS
from extend_final import finish,favour_plateau

# The two older sources are generated from the same light curve.
FIELDS=['expert_fixed','expert_free','auto_score','forced_log_adjustment','prior_score',
        'ia_votes','reject_iib','ia_log_odds','shock','automatic_panel','automatic_panel_recovery']

def stages(early,probs):
    r=early[FIELDS].copy()
    r['p']=probs.original.Ibc
    r['p_ia']=probs.original.Ia
    r['coverage']=np.sqrt(probs.fixed.ratio*probs.screen.ratio)
    r['free']=probs.free.ratio
    return r

def candidates(r,minimum):
    clear=~r.reject_iib&r.ia_votes.eq(0)
    backed=(r.coverage>=.1)&(r.p>=minimum)
    crossed=(r.auto_score>1)&((r.free>2)|((r.free>1)&(r.expert_fixed*np.exp(r.forced_log_adjustment)>1)))
    strong=(r.prior_score>.5)&(r.expert_fixed>2)&(r.expert_fixed*r.expert_free>1)
    return r.assign(panel_queue=clear&(backed|crossed),panel_recovery=clear&(backed|crossed|strong),
                    panel_union=(clear&(backed|crossed|strong))|r.automatic_panel)

def screen(r,s,x,minimum):
    a=candidates(r,minimum)
    q=panels(a,s,x)
    return a,q

def complete(a,q,x,v,free,z):
    k=finish(q,a,v,x,favour_plateau(free,z))
    return k

def decisions(r,s,x,v,free,z):
    """Use cost support or a 2:1 Ibc-to-Ia preference to corroborate weak candidates."""
    a,q=screen(r,s,x,.15)
    h=complete(a,q,x,v,free,z)
    corroborated=r.automatic_panel|(h.cost>1)|(r.p>2*r.p_ia)
    out=pd.DataFrame(dict(original_p=r.p,original_Ia=r.p_ia,coverage=r.coverage,
                 cost=h.cost,free_cost=h.free_cost,ia_warning=h.ia_warning|h.extra_ia|h.knee,
                 iib_warning=h.iib_warning|h.extra_iib|h.line,initial=a.panel_queue,
                 screened=h.queue_add_multi,stable=h.queue_stable,
                 automatic_support=corroborated,expanded=h.queue_more,
                 conservative=h.queue_final&corroborated,automatic=h.queue_more&corroborated,
                 recovery=h.queue_max&corroborated),index=r.index)
    return out

def targets(r,s,x):
    a,h=screen(r,s,x,.15)
    return a.panel_queue&h.queue_wide

