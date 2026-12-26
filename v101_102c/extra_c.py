"""Investigate additional exact, dated, otherwise independent identities. Exclude incomplete windows."""
from registry_c import *
def extra(live=False):
    L.R=R;F.S=S/'tap'
    s=df(R/'search.csv');s['cohort']='tns_annual_log';s.to_csv(R/'search.csv')
    x=L.prepare(live)
    prior=pd.read_csv(OLD/'screen_exclusions.csv.gz')
    x['previous']=B.veto(x,prior)
    x=x[~x.previous].copy()
    print('Clean matches',len(x),flush=True)
    if not len(x):return
    a=L.retrieve(x,live)
    t,d,f=V.catalogue(x,a)
    x['trigger']=t;x['window_ok']=x.trigger.add(90).le(END)
    data={oid:V.matrix(g) for oid,g in d.groupby('oid')}
    x['usable']=[oid in data and B.usable(data[oid]) for oid in x.index]
    x['timely']=(x.log_mjd-x.trigger).between(0,181)&(x.trigger-x.discovery).between(-60,60)
    x['status']=np.select([x.trigger.isna(),~x.window_ok,~x.usable,~x.timely],['no_trigger','censored','few_nights','timing'],default='manual_review')
    x['V11_eligible']=False
    x.to_csv(R/'new_ledger.csv')
    print(pd.crosstab(x.status,x.truth))
if __name__=='__main__':extra('live' in sys.argv)
