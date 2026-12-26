"""Exploratory upper bounds only. No scores or thresholds from this file enter selection."""
from select105 import *

def rank_scores(p,arch):
    if arch!=2:return p[:,2]
    a=p[:,1:].sum(1)
    return np.divide(p[:,2],a,out=np.full_like(a,-1.),where=a>=.5)

def frontier(score,target,blocks,budget):
    # Dynamic program over blocks. Keep tied ranks together. A block may make zero calls.
    best=np.full(budget+1,-1,int)
    best[0]=0
    for b in np.unique(blocks):
        j=np.flatnonzero((blocks==b)&(score>=0))
        ix=j[np.argsort(-score[j])]
        if not len(ix):continue
        edge=np.r_[score[ix][1:]!=score[ix][:-1],True]
        tp=target[ix].cumsum()[edge];fp=(~target[ix]).cumsum()[edge]
        update=best.copy()
        prev=0
        for t,f in zip(tp,fp):
            if f>budget:break
            if t==prev:continue
            prev=t
            base=best[:budget+1-f]
            update[f:]=np.maximum(update[f:],np.where(base>=0,base+t,-1))
        best=update
    # Report maxima at or below each budget, including dominated FP counts.
    return np.maximum.accumulate(best)

def main():
    locked(R/"plan.json")
    assert np.array_equal(frontier(np.array([.9,.9,.8,.7]),np.array([True,False,True,False]),np.array([0,0,1,1]),2),[1,2,2])
    h,x,y,tr,te,f,s=layout()
    scores=[];pos=[];cal=[];miss=[]
    ids=list(range(0,len(POL),6))  # cutoff and retention do not change the fitted rank
    for k in range(5):
        name=f"outer_{k:03}.npz"
        with np.load(CACHE/name) as bank,np.load(F/name) as tab:
            raw=bank["scores"];idx=bank["idx"];nc,nt,ns,ne=bank["sizes"]
            par=tab["pars"]
            assert np.array_equal(idx[-ne:],tab["ids"]) and np.all(y[idx]>=0)
        ix=idx[-ne:];u=h.original.values[ix];pos.extend(ix[u])
        tmp=[]
        for i in ids:
            fi,pi,r,a,c,src,_,_=POL[i]
            p=predict(raw[fi,pi,r],a,c,par[i,:2])
            t=p[-ne:];w=t[u]
            tmp.append(rank_scores(w,a))
            if a==1:
                cc=t[:,1]+t[:,2]
                within=np.divide(t[:,2],cc,out=np.zeros(len(t)),where=cc>0)
                for g,j in zip(SUB,masks(h,ix)):
                    z=(y[ix]==2)&j
                    miss.append(dict(policy_id=i,fold=k,group=g,Ibc=z.sum(),first_miss=sum(z&(cc<.5)),
                              second_miss=sum(z&(cc>=.5)&(within<.5)),both_high=sum(z&(cc>=.5)&(within>=.5))))
            th=idx[nc:nc+nt];v=rank_scores(p[nc:nc+nt],a)
            for j in (i,i+3):
                for b in ([-1] if j==i else [0,1]):
                    borrow=b>=0 and bool(par[j,4+b])
                    mask=h.original.values[th].copy() if src else np.ones(len(th),bool)
                    if b>=0 and not borrow:mask&=h.Q_D.values[th]==b
                    cut=par[j,2+max(b,0)]
                    calls=mask&(v>=cut)
                    tp=sum(calls&(y[th]==2));fp=sum(calls&(y[th]!=2))
                    assert (cut>1)==(tp==0)
                    cal.append(dict(policy_id=j,fold=k,branch=b,borrow=borrow,n=mask.sum(),Ibc=sum(mask&(y[th]==2)),
                              TP=tp,FP=fp,infeasible=cut>1,few=0<tp<5))
        scores.append(np.stack(tmp))
    pd.DataFrame(miss).to_csv(R/"stage_misses.csv",index=False)
    pd.DataFrame(cal).to_csv(R/"threshold_support.csv",index=False)
    ix=np.array(pos);target=y[ix]==2;n=target.sum();neg=len(target)-n
    assert len(set(pos))==len(pos)==4469 and n==191
    budget=int(.04*neg)
    rows=[]
    for i,score in zip(ids,np.hstack(scores)):
        for nm,blocks in [("shared",np.zeros(len(ix),int)),("fold_coverage",2*f[ix]+h.Q_D.values[ix])]:
            tb=frontier(score,target,blocks,budget)
            fp=np.arange(len(tb));ok=(tb>0)&(.083*tb/n>=.70*(.083*tb/n+.917*fp/neg))
            eligible=np.where(ok,tb,0)
            j=eligible.argmax()
            rows.append(dict(policy_id=i,scope=nm,n=len(ix),Ibc=n,TP_02=tb[:int(.02*neg)+1].max(),
                        TP_04=tb.max(),TP_both=eligible[j],FP_both=j,recall=eligible[j]/n,
                        reaches_60=eligible[j]/n>=.60))
    df=pd.DataFrame(rows);df.to_csv(R/"frontier.csv",index=False)
    print(df.groupby("scope")[["TP_02","TP_04","TP_both","recall","reaches_60"]].max())
    # Balanced marginal effects on original parents. No conditioning on rejection.
    full=pd.read_csv(DEV/"full_grid.csv",float_precision="round_trip").merge(pd.read_csv(R/"policies.csv"),left_on="policy_id",right_on="id")
    v=full[full.retain=="all"]
    fields=["AP","low","recall","FPR","macro_F1","loss","balanced","brier","ECE"]
    out=[]
    for g,m in v.groupby("group"):
        for col in COLUMNS[:-1]:
            means=m.groupby(col)[fields].mean()
            for key,row in means.iterrows():out.append(dict(group=g,factor=col,level=key,**row))
    pd.DataFrame(out).to_csv(R/"comparable_margins.csv",index=False)
    corr=df.query("scope=='fold_coverage'").set_index("policy_id")
    for row in v[v.group=="original"].itertuples():
        if row.FPR<=.04 and row.precision_083>=.70:assert row.TP<=corr.loc[row.policy_id//6*6,"TP_both"]
    print("Checked full-support budgets and stage diagnostics")
if __name__=="__main__":main()
