"""Secondary analyses only. Nothing here may alter the hierarchy, cutoffs or guard."""
from policy_l import *
from scipy.special import entr
from scipy.stats import binomtest
def split_weights(h,y,sp,z,ix,d,forecasts):
    # Divide the already fixed reliability gate into measurement and member dispersion.
    p=h[sp];m=len(p);t=y[sp];ok=ix['H']>=0;outs={}
    factor=np.column_stack([fraction(d['H'].loc[p.index],e) for _,_,e in channels.values()])
    for k in range(5):
        _,ca,_,te=roles(h,k)
        cal=p.index.isin(h.index[ca])&ok;test=p.index.isin(h.index[te])&ok
        f=np.load(D/f'e407_{k}.npz');E=f['evidence'][1,:m];C=f['confidence'][1,:m];W=f['alpha'][1]
        prob=z['p'+str(k)][np.maximum(ix['H'],0)];prob[~ok]=1/3
        X=E*(W/np.maximum(W.sum(1,keepdims=True),1.e-10))
        meas=factor[:,None,:]
        disp=np.divide(C,meas,out=np.zeros_like(C),where=meas>0)
        assert disp.max()<1.00001 and disp.min()>=0
        for label,weight in [('neither',1.),('error',meas),('disagreement',disp),('both',C)]:
            s=(X*weight).sum(-1);b=coef(prob,s,t,cal)
            new=correction(prob,s,b,PRIMARY)
            record(outs,label,m,test,decide(new[test],z['cut'+str(k)]))
    for label,name in [('neither','11110'),('both',PRIMARY)]:
        np.testing.assert_allclose(outs[label],forecasts['H__'+name],atol=1.e-8,equal_nan=True)
    return outs
def main():
    h,y,sp,ref,z,ix,d=hostfree();p=h[sp];t=y[sp];m=len(p);f=p.fold.to_numpy();ids=p.index.to_numpy(str)
    Q=np.load(D/'pred.npz');S=np.load(D/'sets.npz');wt=weights(t)
    vols=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    secondary=split_weights(h,y,sp,z,ix,d,Q);effects=[];rows=[];dist={}
    for label,w in secondary.items():
        rows.append(dict(setting=label,**metrics(t,w),**frontier(t,w,f,ids,vols)))
        dist[label]=distribution(t,w,wt)
    table(rows,'weight_split')
    for a,b in [('error','neither'),('disagreement','neither'),('both','error'),('both','disagreement')]:
        summary(dist[a]-dist[b],dict(key=a,base=b),effects)
    table(effects,'weight_effects')
    regions=[];reviews=[];classes=[];budgets=[];pairs=[];changes=[];decisions=[]
    rate=d['H'].loc[p.index].rate_any.to_numpy()
    for name in ['control',PRIMARY,'compact','seed913','flat','hier','10011','01011','00111','11011','11110','11101']:
        w=Q['H__'+name];ok=w[:,3]>=0;v=w[:,2];a=w[:,3];y0=t==2
        for j,cls in enumerate(F.cls):
            u=t==j
            classes.append(dict(model=name,label=cls,n=sum(u),supported=sum(u&ok),recall=np.mean(a[u]==j),**{s:sum(u&(a==i)) for i,s in enumerate(F.cls)},unsupported=sum(u&~ok)))
        for n in [0,5,12,17,27,28,32,56]:
            budgets.append(dict(model=name,maxFP=n,hits=cap(t,v,n),recall=cap(t,v,n)/sum(y0)))
        for j in [0,1]:
            u=ok&((t==j)|y0);cond=v[u]/(v[u]+w[u,j]).clip(1e-10)
            pairs.append(dict(model=name,negative=F.cls[j],auc=auc(y0[u],cond),ap=average_precision_score(y0[u],cond),
                low=cap(t[u],cond,int(sum(t[u]==j)//50))/sum(y0[u]),binary_auc=auc(y0[u],v[u])))
        if name not in ['control',PRIMARY]:continue
        region=S[name];size=region.sum(1);single=(size==1)&ok
        assert np.all(size[~ok]==0)
        strict=np.where(single&region[np.arange(m),np.maximum(a,0).astype(int)],a,-1)
        for j,cls in enumerate(F.cls):
            u=(t==j)&ok
            regions.append(dict(model=name,label=cls,n=sum(t==j),scored=sum(u),incl_true=sum(u&region[:,j]),coverage=region[u,j].mean(),
                                single=sum(u&single),multi=sum(u&(size>1)),empty=sum(u&(size==0)),accepted=sum(u&(strict>=0)),alert=sum(u&(strict==2))))
        for i in range(m):
            decisions.append(dict(model=name,oid=ids[i],truth=t[i],fold=f[i],scored=ok[i],prediction=a[i],p_Ibc=v[i],included='|'.join(np.array(F.cls)[region[i]]),strict=strict[i],rate=rate[i]))
        for tag,score in [('probability',v),('entropy',entr(w[:,:3]).sum(1)),('binary',-np.abs(v-.5)),('set_size',size+v/2)]:
            selected=np.concatenate([queue(np.where((f==k)&ok,score,np.nan),ids,vols[k]) for k in range(5)])
            assert len(set(selected))==21
            reviews.append(dict(model=name,method=tag,n=len(selected),Ibc=sum(y0[selected]),already_alerted=sum(y0[selected]&(a[selected]==2)),unalerted_Ibc=sum(y0[selected]&(a[selected]!=2)),no_rate=sum(~rate[selected])))
    table(classes,'confusion');table(pairs,'boundaries');table(reviews,'review');table(regions,'uncertainty')
    table(decisions,'actions');table(budgets,'budgets')
    for base in ['control','compact']:
        A=Q['H__'+base];B0=Q['H__'+PRIMARY];shift=csv('shifts').set_index('oid')
        for i in np.flatnonzero(A[:,3]!=B0[:,3]):
            changes.append(dict(base=base,oid=ids[i],label=F.cls[t[i]],subtype=p.subtype.iloc[i],rate=rate[i],
                                old=A[i,3],new=B0[i,3],before=A[i,2],after=B0[i,2],**shift.loc[ids[i]].to_dict()))
    table(changes,'changes')
    # Score the complete log of predeclared stress arms, on both their own and shared support.
    comp=[];support=[]
    for arm in ARMS:
        a=Q[arm+'__control'];b=Q[arm+'__'+PRIMARY]
        for name in ['control',PRIMARY,'compact']:
            w=Q[arm+'__'+name];common=(w[:,3]>=0)&(Q['H__control'][:,3]>=0)
            support.append(dict(arm=arm,name=name,n=sum(common),Ibc=sum((t==2)&common),AP=average_precision_score(t[common]==2,w[common,2]),low=low(t[common]==2,w[common,2])))
        da=distribution(t,b,wt)-distribution(t,a,wt)
        summary(da,dict(arm=arm),comp)
    table(support,'shared');table(comp,'stress')
    good=csv('stress').pivot(index='arm',columns='endpoint',values=['lo','hi'])
    check=good['lo'][['AP','low']].ge(-.01).all(axis=1)&good['hi'][['loss','balanced']].le(.025).all(axis=1)&good['hi']['ECE'].le(.01)
    table([dict(arm=i,margins_pass=bool(row)) for i,row in check.items()],'stability')
    intervals=[]
    for name in ['control',PRIMARY,'compact','guard',PRIMARY+'_pooled',PRIMARY+'_sparse']:
        w=Q['H__'+name];alert=w[:,3]==2;t0=t==2
        for endpoint,n,s in [('recall',sum(t0),sum(t0&alert)),('FPR',sum(~t0),sum(~t0&alert)),('raw_precision',sum(alert),sum(t0&alert))]:
            q=binomtest(int(s),int(n)).proportion_ci()
            intervals.append(dict(model=name,metric=endpoint,hits=s,total=n,rate=s/n,lower=q.low,upper=q.high))
    table(intervals,'intervals')
    print(pd.DataFrame(regions).to_string(index=False),pd.DataFrame(reviews).to_string(index=False),sep='\n')
if __name__=='__main__':main()
