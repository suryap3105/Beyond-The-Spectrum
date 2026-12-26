"""Re-score the V10.5 full-size controls on the same original parents. No optimization using later data."""
from assess import *
from math105 import apply as previous
from frontier105 import frontier
def main():
    h=read();y=h.truth.map(B.codes).to_numpy(int)
    x=h.clean.values&h.original.values
    v0,_,t,te=B.dataset()
    assert (t[te]==-1).all()
    q=v0.Q_D.values
    pp={};indices=[]
    for k,new in enumerate(outfiles()):
        prior=ROOT/'v105/results'
        with np.load(prior/'banks'/f"outer_{k:03}.npz") as a,np.load(prior/'factorial'/f"outer_{k:03}.npz") as b,np.load(new) as current:
            j=b["ids"]
            z=v0.original.values[j];ix=h.index.get_indexer(v0.index[j[z]])
            assert min(ix)>=0 and np.array_equal(t[j[z]],y[ix]) and (h.fold.values[ix]==k).all()
            indices.extend(ix)
            raw=a["scores"][:,:,:,-len(j):]
            for num in [24,600,601,588]:
                p,d=previous(raw,num,b["pars"][num],q[j])
                pp.setdefault("prior_"+str(num),np.full((len(h),4),np.nan))[ix]=np.column_stack([p,d])[z]
            for name0 in current["names"]:
                pp.setdefault(str(name0),np.full((len(h),4),np.nan))[current['ids']]=current[name0]
    assert sorted(indices)==list(np.flatnonzero(h.original.values))
    assert np.isclose(metric(y[h.original.values],pp['prior_600'][h.original.values])['AP'],.3806,atol=.00006)
    out=[];bound=[]
    for name0,v in pp.items():
        assert np.isfinite(v[x,3]).all()
        for group,g in [('clean_original',x),('clean_original_sparse',x&~h.Q_D.values),('clean_matched',x&h.prior_support.values)]:
            m=metric(y[g],v[g])
            out.append(dict(key=name0,group=group,**m))
        if (v[x,3]<0).any():continue
        target=y[x]==2;nt=sum(target);ng=sum(~target)
        for label,b in [('global',np.zeros(sum(x),int)),('flexible',h.fold.values[x]*2+h.Q_D.values[x])]:
            tt=frontier(v[x,2],target,b,int(.04*ng))
            ff=np.arange(len(tt))
            allowed=(tt>0)&(.083*tt/nt>=.7*(.083*tt/nt+.917*ff/ng))
            best=np.where(allowed,tt,0);w=best.argmax()
            bound.append(dict(key=name0,scope=label,n=sum(x),Ibc=nt,required=int(np.ceil(.6*nt)),
                TP_under_both=best[w],FP=ff[w],recall=best[w]/nt,TP_02=tt[:int(.02*ng)+1].max(),TP_04=tt.max()))
    df=pd.DataFrame(out)
    df.to_csv(R/"common_history.csv",index=False)
    pd.DataFrame(bound).to_csv(R/"ranking_limits.csv",index=False)
    print(df[(df.group=='clean_original')&df.key.isin(['prior_600','prior_601',tag('survey',0),tag('survey',3),tag('survey',15),tag('dated',0),tag('preserve',0)])][['key','TP','FP','AP','low','recall','balanced']].round(4).to_string(index=False))
if __name__=='__main__':main()
