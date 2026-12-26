"""Exploratory fixed-cost schedule replacement, and unchanged residual models on extra real data."""
from math_m import *
from base_h import parent_data
from train_k import build,matrices,SOFT
from measure_k import joint,recovery
from color_j import features
from base_k import apply
from model_j import adjust
def run():
    check();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];t=y[sp];m=len(t);f=p.fold.to_numpy();ids=p.index.to_numpy(str)
    visit=csv('visits');map0={tag:q.set_index('oid').loc[ids] for tag,q in visit.groupby('arm')}
    base=np.load(J/'frozen.npz');old_visits=j.csv('visits');ix=old_visits[old_visits.arm=='H'].set_index('oid').loc[ids].idx.to_numpy()
    hist=joblib.load(J/'views.joblib');views=[hist[o]['H'] for o in h.index];dust=h.MWEBV.to_numpy()
    X=np.stack([represent(a,e) for a,e in zip(views,dust)])
    arms=['H','direct','replace_same','replace_opposite','after_same','after_opposite']
    rows=[];obs=[];summary0=[];features0=[];memo={}
    for tag in arms:
        for o in ids:
            a,lim=curves[o];e=p.at[o,'MWEBV']
            ix0=np.fromstring(map0[tag if tag in map0 else 'H'].at[o,'selected'],dtype=int,sep=' ')
            sel=ix0
            if tag.startswith('replace') and len(ix0)==7:
                # Keep the first five attempts after trigger. At the next scheduled opportunity
                # start requesting a filter. No lookahead or knowledge of future success.
                sel=ix0[:-1]
                for j0 in range(ix0[-1],len(a)):
                    if a[j0,0]-a[0,0]>90:break
                    if (a[j0,1]==a[ix0[-2],1])==(tag=='replace_same'):
                        sel=np.r_[sel,j0];break
            assert len(sel)<=7+int(tag.startswith('after')) and a[sel[-1],0]-a[0,0]<=90
            q=a[sel];d=q[np.isfinite(q[:,2])&((q[:,4]==0)|(tag=='H')),:4]
            state=(o,d.tobytes())
            if state not in memo:
                memo[state]=(G.vec(d,lim,e)[0] if B.usable(d) else np.full(121,np.nan,'f'),dict(**features(d,e),**joint(d,e)),represent(d,e))
            u,v,w=memo[state];features0.append(u);rows.append(dict(oid=o,arm=tag,**v));obs.append(w)
            summary0.append(dict(oid=o,arm=tag,attempts=len(sel)-1,seconds=cost[o][sel[1:]].sum(),returned=len(d),changed=not np.array_equal(sel,ix0),last=q[-1,0]-q[0,0]))
        print('budget inputs',tag,flush=True)
    A=np.array(features0);W=np.array(obs);ok=np.isfinite(A).any(1)
    mat=pd.concat([matrices(h,sp).iloc[:4*len(h)],recovery(pd.DataFrame(rows))],ignore_index=True)
    out={};archive=np.load(D/'refined.npz');vols=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    for k in range(5):
        tr,ca,th,te=roles(h,k);cal=p.index.isin(h.index[ca])&ok[:m];test=f==k;cut=base['cut'+str(k)]
        model,_=F.frozen(A[ok],k);old=np.full((len(A),3),1/3.);old[ok]=model(A[ok])
        assert np.array_equal(ok[:m],ix>=0)
        np.testing.assert_allclose(old[:m][ok[:m]],base['p'+str(k)][ix[ok[:m]]],atol=1.e-8)
        s=np.column_stack([build(mat,y,tr,c,'compact',SOFT,True,False)[0] for c in range(2)])
        beta=adjust(old[:m],s[:m],t,cal)
        predictions={'raw':decide(old,cut),'compact':apply(old,s,beta,cut)}
        tx=encode(X,tr);u=tx(X[tr]);lab=y[tr];diff,near=allocation(lab,u)
        for mode in ['natural','adasyn','adaptive']:
            seed=71;rng=np.random.default_rng(seed+10000*k)
            idx=samples(lab,diff,mode,rng) if mode!='natural' else np.array([],int)
            if mode=='natural':syn=u[idx]
            elif mode=='adasyn':
                b=near[idx,rng.integers(5,size=len(idx))]
                syn=u[idx]+rng.random((len(idx),1))*(u[b]-u[idx])
            else:
                sim=[];post={}
                for i in tr[idx]:
                    a=views[i]
                    if i not in post:
                        mu,C=posterior(a,a);post[i]=mu,np.linalg.cholesky(C)
                    sim.append(represent(draw(a,post[i],rng,'gp'),dust[i]))
                syn=tx(np.array(sim))
            md=ExtraTreesClassifier(n_estimators=128,random_state=seed+137*k,n_jobs=1,min_samples_leaf=6).fit(np.r_[u,syn],np.r_[lab,lab[idx]])
            q=md.predict_proba(tx(W));S0=[]
            for c in range(2):
                z=np.log((q[:,2]+.01)/(q[:,c]+.01));g=z[:m][cal]
                S0.append(((z-g.mean())/max(.1,g.std())).clip(-3,3))
            s=np.array(S0).T
            predictions[mode]=apply(old,s,adjust(old[:m],s[:m],t,cal),cut)
        for name,w in predictions.items():
            for j0,arm in enumerate(arms):
                q=slice(j0*m,(j0+1)*m);sel=test&ok[q]
                record(out,name+'_'+arm,m,sel,w[q][sel])
        print('budget fold',k,flush=True)
    np.savez_compressed(D/'budget.npz',ids=ids,**out)
    tab=table(summary0,'budget_usage')
    ref0=np.load(D/'follow.npz')
    for name in ['raw','compact']:
        for arm in ['H','direct','after_same','after_opposite']:
            np.testing.assert_allclose(out[name+'_'+arm],ref0[name+'_'+arm],equal_nan=True,atol=1.e-8)
    for name in ['natural','adasyn','adaptive']:
        np.testing.assert_allclose(out[name+'_H'],archive['residual_'+name+'_fixed'],equal_nan=True,atol=1.e-8)
    score=[];effects=[];wt=weights(t);cache={}
    def calc(name):
        if name not in cache:cache[name]=distribution(t,out[name],wt)
        return cache[name]
    for name,w in out.items():
        model,arm=name.split('_',1);v=ref.copy();v[sp]=w
        for pop,mask in [('sparse',sp),('combined',np.ones(len(y),bool))]:
            score.append(dict(key=name,population=pop,model=model,arm=arm,ordinary_sparse=sum((w[:,3]==2)&p.subtype.isin(['SN Ib','SN Ic'])),queue_sparse=frontier(t,w,f,ids,vols)['queueTP'],**metrics(y[mask],v[mask])))
        for b in dict.fromkeys([model+'_direct','natural_'+arm]):
            if name==b:continue
            d=calc(name)-calc(b);summary(d,dict(key=name,base=b),effects)
            lo,hi=np.quantile(d[1:,0],[.025,.975]);effects.append(dict(key=name,base=b,endpoint='AP95',delta=d[0,0],level=.95,lo=lo,hi=hi))
    table(effects,'budget_effects');m1=table(score,'budget_metrics')
    print(m1[m1.population=='sparse'][['key','TP','FP','AP','low','macro_F1','queue_sparse']].round(4).to_string(index=False))
if __name__=='__main__':run()
