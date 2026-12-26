"""Paired parent-level uncertainty. No E scores are consulted here."""
from base_e import *
from scipy.stats import binomtest
def run():
    t=pd.read_csv(R/'schedules.csv')
    h=read('evidence');j=t[t['mode']=='ordinary'].set_index('object_id')
    g=t[t['mode']=='guard'].set_index('object_id').loc[j.index]
    s=h.loc[j.index]
    assert not (j.usable&~g.usable).any()
    rows=[]
    for label,mask in [('sparse',~s.quality),('sparse_Ibc',~s.quality&s.reference_class.eq('Ibc')),('sparse_report_Ibc',~s.quality&s.spectral_report&s.reference_class.eq('Ibc'))]:
        for key in ['repeat','precise_repeat','usable']:
            x=j.loc[mask,key].astype(int);y=g.loc[mask,key].astype(int)
            d=(y-x).values;n=len(d);gain=int(sum(d==1));loss=int(sum(d==-1))
            ci=np.quantile(np.random.default_rng(10105).choice(d,size=(10000,n)).mean(1),[.025,.975])
            rows.append(dict(group=label,metric=key,n=n,before=x.sum(),after=y.sum(),gain=gain,loss=loss,
                difference=d.mean(),lower=ci[0],upper=ci[1],p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.))
    w=pd.DataFrame(rows);w.to_csv(R/'paired_coverage.csv',index=False)
    print(w.round(4).to_string(index=False),flush=True)
    z=U.read(R/'repair_oof.npz');y=z['y'];ok=z['ok'];sp=z['sp'];test=z['test']
    arms=list(pd.read_csv(R/'repair_metrics.csv').arm.unique())
    rows=[]
    for group,b in [('sparse',test&sp),('combined',test)]:
        for arm in arms:
            p=z[arm];v=z['frozen'];pos=b&(y==2);neg=b&(y!=2)
            d=(p[:,3]==2).astype(int)-(v[:,3]==2).astype(int)
            ci=np.quantile(np.random.default_rng(10109).choice(d[pos],size=(10000,sum(pos))).mean(1),[.025,.975])
            rows.append(dict(group=group,arm=arm,Ibc=sum(pos),recovered=sum(d[pos]==1),lost=sum(d[pos]==-1),increase_FP=sum(d[neg]),delta_recall=d[pos].mean(),lower=ci[0],upper=ci[1]))
    pd.DataFrame(rows).to_csv(R/'operating_changes.csv',index=False)
    # Descriptive separation bound at the frozen low-FPR ceiling. No threshold exported.
    w=[]
    for arm in arms:
        for group,b in [('sparse',test&sp),('combined',test)]:
            q=z[arm];p=b&(y==2);m=b&(y!=2);n=sum(p)
            valid=b&ok;order=np.flatnonzero(valid)[np.argsort(-q[valid,2],kind='stable')]
            last=np.r_[np.diff(q[order,2])!=0,True]
            tp=np.cumsum(y[order]==2)[last];fp=np.cumsum(y[order]!=2)[last]
            select=(fp<=.04*sum(m))&(.083*tp/n>=.70*(.083*tp/n+.917*fp/sum(m)))
            w.append(dict(arm=arm,group=group,Ibc=n,missing=sum(p&~ok),missed_to_Ia=sum(p&(q[:,3]==0)),missed_to_II=sum(p&(q[:,3]==1)),
                         optimistic_max_tp=int(tp[select].max(initial=0)),required=int(np.ceil(.60*n))))
    t=pd.DataFrame(w);print(t.head(2).to_string(index=False));t.to_csv(R/'ranking_diagnostic.csv',index=False)
    a=pd.read_csv(R/'review_packet.csv',index_col=0);b=pd.read_csv(R/'blind_screen.csv',index_col=0).loc[a.index]
    assert len(a)==139 and not b.accepted.any()
    ex=json.loads((P/'blind_search.json').read_text())
    assert {v['parent'] for v in ex['rows']}==set(read('blind44').parent)
    f=pd.DataFrame(ex['facts']).set_index('object_id')
    assert (a.loc[f.index,'parent']==f.parent).all()
    d=b.join(f.drop(columns='parent'));d['decision']=d.decision.fillna('No defensible published subtype found')
    output(d,'public_review')
    # Keep audit-only notes independent of the export sent to an external reviewer.
    print('Public audit',len(d),sum(d.accepted),flush=True)
if __name__=='__main__':run()
