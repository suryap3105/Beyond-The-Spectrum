"""Present the registered queue changes, with frozen catalogue and host information."""
from host_exploration.queues import *
def run():
    verify(E/'results')
    q=pd.read_parquet(C/'lock/scores.parquet')
    host=pd.read_parquet(C/'hosts/features.parquet')
    z=pd.read_parquet(E/'lock/scores.parquet')
    t=pd.read_csv(C/'outcomes/labels.csv')
    old=pd.read_csv(C/'lock/queues.csv')
    add=pd.read_csv(E/'lock/queues.csv')
    flags=pd.read_csv(E/'results/changes.csv').query("scope=='pooled'").set_index(['arm','k'])
    assert q.parent.equals(t.parent) and q.parent.equals(host.parent) and q.idx.equals(z.idx)
    tab=q[['parent','year','idx','n','sparse','source']].copy()
    tab['catalogue']=t.label
    for a,data in [('P0',q),('H1',z),('H2',z)]:
        tab['rank_'+a]=data[a].groupby(q.year).rank(method='min',ascending=False).astype('Int64')
    for col in ['method','redshift','sigma_z','peak_abs','peak_err','gr','luminosity','dlr','status']:tab[col]=host[col]
    rows=[]
    for k in [25,10,50]:
        base=set(old.idx[old.k.eq(k)&old.arm.eq('P0')])
        for a in ['H1','H2']:
            sel=set(add.idx[add.k.eq(k)&add.arm.eq(a)])
            for name,ids in [('added',sel-base),('lost',base-sel)]:
                v=tab.loc[sorted(ids)].copy()
                v.insert(0,'change',name);v.insert(0,'arm',a);v.insert(0,'capacity',k)
                assert t.kind.loc[v.idx].eq(1).sum()==flags.loc[(a,k),name]
                rows.append(v)
    write(E/'turnover.csv',pd.concat(rows,ignore_index=True))
if __name__=='__main__':run()
