"""Retrospective candidate policies. No labels, dates, locations or identities used to make decisions."""
from extend_replay import inference,cached,score,model
from extend_policy import OUT,OLD,read,load_test,interval,decision,pd,np,threadpool_limits
from extend_model import ARMS,config

def decide(old,a,b,x,prior):
    # a and b contain log odds after removing the enlarged training prior.
    # Restore the original prior for weak automatic support and root-prior cost elsewhere.
    ia_prior=np.log(prior[0]/prior[-1])
    weak=old.auto_score<1
    common=(a.Ia+ia_prior>0)&weak
    ia=common|((a.Ia+.5*ia_prior>0)&(old.expert_free<1))
    confident=np.log(1.5)
    iib=((a.IIb>confident)&weak)|((x.sed_IIb_preference>0)&
             ((a.IIb_trees>confident)|((a.IIb_trees>0)&(old.shock>0))))
    # Supplement with corroboration from physically distinct evidence.
    either=np.maximum(a.Ia_trees,a.Ia_linear)+ia_prior>0
    corroboration=(old.ia_log_odds>1)|(old.expert_fixed<1)|(old.expert_free<1)
    thermal=(np.minimum(a.Ia,b.Ia)+.5*ia_prior>0)&(x.ia_fit_cost<.7)
    ia_panel=ia|(weak&either)|((a.Ia_trees+.5*ia_prior>0)&corroboration)|thermal
    iib_panel=iib|((a.IIb>confident)&(old.expert_fixed<1))|(
        (a.IIb_trees>confident)&(old.expert_fixed<1)&(old.expert_free<1))
    basic=~(ia|iib)
    good=~(ia_panel|iib_panel)
    # High-confidence new admissions are assessed separately from review of incumbents.
    strict=(a.cost>2)&~iib_panel
    joint=(a.cost>1)&(b.cost>1)
    automatic=old.automatic_panel&good
    auto_more=old.automatic_panel_recovery&good
    result=dict(ia_log_lr=a.Ia,iib_log_lr=a.IIb,ii_log_lr=a.II,cost=a.cost,free_cost=b.cost,
        ia_warning=ia_panel,iib_warning=iib_panel,automatic=automatic,
        automatic_more=auto_more,automatic_strict=automatic|(auto_more&strict))
    if 'panel_queue' in old:
        base=old.panel_queue&good
        kept=old.panel_queue&basic
        new=~old.panel_queue
        result.update(queue_ia=old.panel_queue&~ia,queue_iib=old.panel_queue&~iib,
             queue_basic=kept,queue_screen=base,
             queue_add=base|(new&old.panel_recovery&strict),
             queue_basic_add=kept|(new&old.panel_recovery&strict),
             queue_strict=base|(new&old.panel_union&strict),
             queue_agree=base|(old.panel_union&joint&good),
             queue_balance=base|(old.panel_union&(a.cost>1)&good),
             queue_full=base|(old.panel_union&good),
             queue_union=base|(new&old.panel_union&~(ia|iib)),
             queue_extended=base|(new&old.panel_union&(strict|good)))
    return pd.DataFrame(result,index=old.index)

def summary(d,r,q):
    results=[]
    for name in ['panel_queue','panel_recovery','panel_union','automatic_panel','automatic_panel_recovery']:
        results.append(dict(arm=name,group='all',**decision(d,r[name])))
    for name,k in q.items():
        if not name.startswith(('automatic','queue')):continue
        ref=r.automatic_panel if name.startswith('automatic') else r.panel_queue
        groups={'all':d.n.gt(0),'sparse':d.n.lt(14),'dense':d.n.ge(14),'z':d.z.notna(),'missing':d.z.isna()}
        groups.update({str(int(y)):d.year==y for y in d.year.unique()})
        for tag,mask in groups.items():
            s=decision(d[mask],k[mask])
            s.update(arm=name,group=tag,N=mask.sum(),original68=int((r.panel_queue&mask&k)@d.y),
                     automatic68=int((r.automatic_panel&mask&k)@d.y),fp36=int((d.at36&k&mask)@(1-d.y)),
                     fp46=int((r.panel_queue&k&mask)@(1-d.y)))
            if tag=='all':s.update(interval(d,k,ref))
            results.append(s)
    return pd.DataFrame(results)

def run():
    d,r=read()
    a,b=[load_test(k,d.index) for k in ['fixed','free']]
    x=pd.read_parquet(OUT/'physical_base_fixed.parquet').loc[d.index]
    q=decide(r,a,b,x,model('fixed')[2])
    t=summary(d,r,q)
    t.to_csv(OUT/'results_metrics.csv',index=False)
    full=pd.concat([d[['oid','label','family','species','y','year','n','old_cut','preserve','at36']],
              r[['panel_queue','panel_recovery','panel_union','automatic_panel','automatic_panel_recovery']],q],axis=1)
    full.to_csv(OUT/'results.csv')
    full.loc[r.panel_queue&d.y.eq(0)].to_csv(OUT/'review46.csv')
    print(t.loc[t.group=='all',['arm','tp','fp','retained','original68','automatic68','Ia','IIb','II_other','sparse','fp36','F1']].round(4).to_string(index=False),flush=True)
    return q

class ExtendedCandidate:
    """Pass the original early flux and extended measurements as separate inputs to replay both channels."""
    def predict(self,visits,info,limits=None,previous_flux=None,host=None,extended_flux=None,queue=None):
        old,s,x=inference(visits,info,limits or {},previous_flux or {},host,
                          (previous_flux or {}) if extended_flux is None else extended_flux,['fixed','free'],queue)
        return decide(old,s['fixed'],s['free'],x,model('fixed')[2])

if __name__=='__main__':
    with threadpool_limits(limits=1):run()

