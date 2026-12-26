"""No simulated object enters a live ledger. Verify the receipt-clock implementation against C."""
from prospective_e import *
from copy import deepcopy
def run():
    check('histories');streams=joblib.load(R/'histories.joblib');h=read('coverage')
    rows=[]
    for k,v in streams.items():
        e=v['events'];r=h.loc[k]
        for name in ('ordinary','guard'):
            for delay in (0,1,3):
                used=[0];obs=[list(e[0,:4])];anchor=None;delivery=[]
                for i,event in enumerate(e[1:],1):
                    now=event[0]
                    while delivery and delivery[0][0]<=now:anchor=receive(obs,anchor,delivery.pop(0)[1])
                    action=choice(name,e[0,0],anchor,obs,now,len(used)-1)
                    if action=='complete':break
                    if action=='take':
                        used.append(i)
                        if event[4]==0 and np.isfinite(event[2]):delivery.append((now+delay,list(event[:4])))
                if delay==0:assert np.array_equal(used,Q.choose(e,np.full(len(e),np.nan),name)[0])
                q=e[used];z=q[np.isfinite(q[:,2]),:4];p=V.pairs(z,r.MWEBV)
                rows.append(dict(object_id=k,group=r.status,mode=name,simulated_delay_days=delay,usable=B.usable(z),repeated=len(p)>1 and np.ptp(p[:,0])>=5,spent=len(used)-1))
    t=pd.DataFrame(rows)
    g=t.groupby(['group','mode','simulated_delay_days']).agg(n=('object_id','size'),usable=('usable','sum'),repeated=('repeated','sum'),spent=('spent','sum'))
    g.to_csv(R/'latency_sensitivity.csv');print(g.loc['sparse'].to_string(),flush=True)
    # Exercise admission failure, lost nights, delayed packet, forecast gate, duplicate and late budget cases.
    n=61500.;oid='fixture';cfg=dict(start_mjd=n-1,close_mjd=n+1,overhead_s=25)
    a=dict(arm='guard',t=n,obs=[[n,0,100.,1.]],anchor=None,visits={},pending=None,spent=0.,overhead=0.,attempts=0,packets=['init'],last=n)
    state={oid:a}
    def go(k,i,now,**kw):return advance(state,dict(object_id=oid,kind=k,visit=str(i),**kw),now,cfg)
    def offer(i,t,sec=30,oh=4):return go('offer',i,t-.001,field=7,band=1,planned=t,seconds=sec,overhead_cap=oh)
    def attempt(i,t,result):return go('attempt',i,t+.001,start=t,seconds=30,overhead=4,weather='logged',result=result)
    def packet(i,t,now,src='direct'):return go('packet',i,now,obs=t,flux=105.,error=1.,depth=20.,broker_mjd=t+.003,processed_mjd=t+.002,source=src,packet_id=str(i))
    def deny(fn):
        try:fn()
        except (ValueError,KeyError):return
        raise AssertionError('bad row accepted')
    assert offer(1,n+.1)=='take';deny(lambda:offer(2,n+.15))
    assert attempt(1,n+.1,'observed')=='charged'
    deny(lambda:packet(1,n+.1,n+.101));packet(1,n+.1,n+.2);deny(lambda:packet(1,n+.1,n+.21))
    assert offer(2,n+1)=='take';attempt(2,n+1,'weather');assert a['attempts']==2 and a['spent']==60
    deny(lambda:packet(2,n+1,n+1.1))
    assert offer(3,n+1.1)=='take';attempt(3,n+1.1,'observed');packet(3,n+1.1,n+1.2,'forced')
    assert offer(4,n+1.3)=='take';attempt(4,n+1.3,'observed');packet(4,n+1.3,n+1.4)
    assert offer(5,n+2)=='gap';deny(lambda:attempt(5,n+2,'observed'))
    assert offer(6,n+6,90)=='budget';assert offer(7,n+7,30,11)=='budget'
    assert offer(8,n+8)=='take';attempt(8,n+8,'failed')
    assert offer(9,n+9)=='take';attempt(9,n+9,'failed')
    assert offer(10,n+10)=='complete' and a['spent']==180
    assert choice('guard',n,None,a['obs'],n+91,0)=='expired'
    deny(lambda:process(ROOT/'should_not_be_created',P/'registration.example.json','{}'))
    print('Matched',len(streams)*2,'immediate-delivery schedules. Clock and cost checks passed.')
if __name__=='__main__':run()
