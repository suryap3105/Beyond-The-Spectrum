"""Historical-only selection and equal-window sensitivity, freeze before later identities."""
from ab import *
C=D/'confirmation'
def queues(a,b,score,keep,bs=2000):
    rng=np.random.default_rng(1472026)
    ids=[]
    for yr in (2021,2022,2023):
        ix=np.flatnonzero(keep&(a.year.to_numpy()==yr))
        ids.append(np.vstack([ix,rng.choice(ix,(bs,len(ix)),replace=True)]))
    for k in (10,25,50):
        sets={}
        for name,vals in score.items():
            sel=[]
            for z in ids:
                w=np.where(b[z],vals[z],np.nan)
                order=np.argsort(-w,axis=1,kind='stable')[:,:k+1]
                r=np.take_along_axis(w,order,axis=1)
                sel.append(np.where(r[:,:k]>np.nan_to_num(r[:,k,None],nan=-np.inf),np.take_along_axis(z,order[:,:k],axis=1),-1))
            sets[name]=np.hstack(sel)
        yield k,sets
def main():
    a,h=before('confirmation/select.py')
    y=families(a).to_numpy()[924:]==1
    a=a.iloc[924:].reset_index(drop=True)
    ref=pd.read_csv(D/'a_cv/frozen.csv',float_precision='round_trip')
    cut=pd.read_csv(D/'a_input/roster.csv').iloc[924:].reset_index(drop=True)
    assert cut.parent.equals(a.parent) and ref.manifest_row.equals(a.manifest_row)
    equal=ref.n.eq(cut.visits).to_numpy()
    assert equal.sum()==2681 and cut.calendar_capped[~equal].all()
    score=dict(P0=ref.P0prime_raw.to_numpy())
    for n,path in [('SP',D/'a_spp/chronological.csv'),('SPcuts',C/'cuts_development.csv'),('nested',C/'nested_development.csv')]:
        r=pd.read_csv(path,float_precision='round_trip')
        assert r.idx.equals(cut.idx)
        score[n]=r[n].to_numpy()
    out=[];success={}
    for scope,keep in [('full',np.ones(len(y),bool)),('equal',equal)]:
        for k,sets in queues(a,ref.admit.to_numpy(),score,keep):
            tp={n:((z>=0)&y[z]).sum(axis=1) for n,z in sets.items()}
            for name,z in sets.items():
                t=tp[name];d=tp['P0']-t
                out.append(dict(scope=scope,n=keep.sum(),ibc=y[keep].sum(),k=k,arm=name,reviews=(z[0]>=0).sum(),tp=t[0],lo=np.quantile(t[1:],.025),hi=np.quantile(t[1:],.975),
                    P0_minus=d[0],diff_lo=np.quantile(d[1:],.025),diff_hi=np.quantile(d[1:],.975)))
                if k==25 and scope=='equal':success[name]=set(z[0][(z[0]>=0)&y[z[0]]])
    rows=pd.DataFrame(out)
    assert rows.query('scope=="full" & k==25').tp.tolist()[:2]==[39,23]
    order=read(C/'CONFIG.json')['comparison_priority']
    opponent=max(order,key=lambda k:len(success[k]))
    p,q=success['P0'],success[opponent]
    write(C/'fairness.csv',rows)
    assets=[C/n for n in ('spcuts.txt','transform.csv','nested.txt','nested_transform.csv','public.txt','public.yaml','CONFIG.json','fairness.csv')]
    assets+=[D/'eligibility/freeze.json',D/'a_spp/receipt.json',D/'host_scores/receipt.json']
    save(C/'selection.json',dict(best=opponent,g=len(p)-len(q),discordance=len(p^q),shared=len(p&q),
        hashes={v.relative_to(D).as_posix():digest(v) for v in assets}))
    print(rows[rows.k==25].to_string(index=False),opponent)
if __name__=='__main__':main()
