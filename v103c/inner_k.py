"""Operating-point instability at fixed classifier scores. Reuse the exact inner identities and untouched outer parents."""
from apply_k import *
def run():
    K.init();C.verify(R/'fixed_seal.json')
    rows=[]
    def boot(rng,j):
        return np.concatenate([rng.choice(j[K.y[j]==c],sum(K.y[j]==c)) for c in range(3)])
    for rep in range(5):
        a=load(rep,'pool');test=a['test'];pos=a['pos']
        ix=test[~K.q[test]]
        for extra in [0,1]:
            ca=a['cal2' if extra else 'cal'];th=a['cut2' if extra else 'cut']
            def get(j):return np.searchsorted(pos,j)
            target=np.r_[th,ix]
            loc=np.full(N,-1,int);loc[th]=np.arange(len(th))
            for mode in ['legacy','partial']:
                rng=np.random.default_rng(103755+rep+10*extra)
                raw=a['gr_peak']
                def values(ids):
                    p=calibrator(raw[get(ids)],K.y[ids],K.cell[ids],K.binary[ids],mode)
                    return transform(raw[get(target)],K.cell[target],K.binary[target],mode,p)[:,2]
                base=values(ca);t=len(th)
                cut=operating(K.y[th],base[:t])['cut'];old=base[t:]>=cut
                for n in range(200):
                    b=boot(rng,ca);u=boot(rng,th);v=values(b)
                    for variation,z,j in [('calibration',v,th),('cutoff',base,u),('joint',v,u)]:
                        finding=operating(K.y[j],z[loc[j]])
                        threshold=finding['cut'];call=z[t:]>=threshold
                        truth=K.y[ix]==2
                        rows.append(dict(fold=rep,more=extra,method=mode,vary=variation,draw=n,failed=threshold>1,
                                    reason=finding['reason'],cut=threshold,n=len(ix),Ibc=sum(truth),TP=sum(truth&call),FP=sum(~truth&call),
                                    calls=sum(call),changes=sum(call!=old),changed_Ibc=sum((call!=old)&truth)))
        print('Inner draw check',rep,flush=True)
    a=pd.DataFrame(rows)
    dump(a,'inner_draws')
    def summarize(g):
        return dict(draws=len(g),failed=g.failed.mean(),empty=g.calls.eq(0).mean(),recall=g.TP.sum()/g.Ibc.sum(),
                   fpr=g.FP.sum()/(g.n-g.Ibc).sum(),flip_rate=g.changes.sum()/g.n.sum(),ibc_flip_rate=g.changed_Ibc.sum()/g.Ibc.sum())
    out=[dict(more=i,method=k,vary=t,**summarize(g)) for (i,k,t),g in a.groupby(['more','method','vary'])]
    dump(pd.DataFrame(out),'instability')
    print(pd.DataFrame(out).query("vary=='joint'").round(4).to_string(index=False))
if __name__=='__main__':run()
