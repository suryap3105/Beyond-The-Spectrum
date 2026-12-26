"""Post-replay diagnostics. Future measurements never enter the decision code."""
from eig_i import *
from scipy.stats import spearmanr
def check():
    lock();h,Y,sp,ref,s,curves,cost=parent_data();p=h[sp];truth=pd.Series(Y,index=h.index)
    v=csv('visits');z=np.load(D/'timing.npz');f=csv('offers').fillna('');ch=np.load(D/'channels.npz')
    # Closed-form channel cross-checks.
    pi=np.array([.50,.45,.05]);assert abs(information(pi,np.ones((1,3,4))/4)[0])<1.e-12
    perfect=np.eye(3)*.999999999997+1e-12
    assert abs(information(pi,perfect[None])[0]+pi@np.log2(pi))<1e-8
    banks={};checks=0;x=library(h)
    for k in range(5):
        tr,ca,th,ix=roles(h,k);assert not set(tr)&set(np.r_[ca,th,ix])
        for version in ['base','shuffle','ext','sparse']:
            b=Channel.__new__(Channel);b.q=ch[f'{k}_{version}'];b.rate=ch[f'{k}_rate'];b.p=ch[f'{k}_p'];banks[k,version]=b
            fit=tr[sp[tr]] if version=='sparse' else tr
            b.x=x[fit];b.y=Y[fit]
            if version=='sparse':b.p=np.bincount(b.y)/len(fit)
            assert np.allclose(b.p,np.bincount(Y[fit])/len(fit))
    diag=[]
    for r in f.itertuples():
        oid=r.oid;k=int(p.at[oid,'fold']);b=banks[k,r.arm if r.arm in ['ext','shuffle'] else 'sparse' if r.arm.startswith('r') and r.arm[2]=='1' else 'base']
        a=curves[oid][0];u=a[r.i];pr=np.array([r.pIa,r.pII,r.pIbc])
        # Expected reduction of entropy computed independently of the optimizer.
        hist=tuple(tuple(map(int,s.split('.'))) for s in r.history.split('|') if s)
        q=(b.conditional(hist) if r.arm.startswith('r') and r.arm.endswith('1') else b.q)[r.cell];mix=pr@q;post=q*pr[:,None]/mix
        expect=(-pr@np.log2(pr)+np.sum(mix*post*np.log2(post)))*b.rate[r.cell]
        assert abs(expect-r.bits)<1.e-10 and np.isclose(pr.sum(),1.)
        if r.reason=='take':assert r.bits+1.e-10>=.75*r.best
        if r.reason=='wait':assert r.bits<.75*r.best+1.e-10 and r.gap<7
        success0=u[4]==0 and np.isfinite(u[2])
        # Archived offers only. This post hoc measure uses truth and cannot be a selector.
        score=np.log2(q[truth.at[oid],label(u,a[0,2])]/mix[label(u,a[0,2])]) if success0 else 0.
        diag.append(dict(oid=oid,arm=r.arm,fold=k,cls=truth.at[oid],reason=r.reason,selected=r.reason!='wait',
                         gain=r.bits,actual=score,direct=success0,rate=b.rate[r.cell]))
    d=pd.DataFrame(diag)
    g=d.groupby(['arm','reason']).agg(offers=('oid','size'),events=('oid','nunique'),expected_bits=('gain','mean'),realized_bits=('actual','mean'),direct=('direct','mean'),estimated_direct=('rate','mean')).reset_index()
    table(g,'forecast_check');print(g[g.arm=='eig'].round(5).to_string(index=False))
    trace=[]
    for name,w in d.groupby('arm'):
        selected=w[w.selected];per=selected.groupby('oid').agg(gain=('gain','mean'),actual=('actual','mean'),cls=('cls','first'))
        boot=np.random.default_rng(129).choice(per.actual.to_numpy(),(2000,len(per)),replace=True).mean(1)
        trace.append(dict(arm=name,n=len(per),expected=per.gain.mean(),actual=per.actual.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                          rho=spearmanr(per.gain,per.actual).statistic,actual_Ibc=per[per.cls==2].actual.mean(),Ibc=sum(per.cls==2)))
    print(table(trace,'realized').round(5).to_string(index=False))
    compare=[]
    for other in [MAIN,'d1g3c0','d1g7c0','prior','shuffle','ext','Ib','Ic','binary','strict','loose']:
        primary=v[v.arm=='eig'].set_index('oid').loc[p.index];u=v[v.arm==other].set_index('oid').loc[p.index]
        diff=(u.selected!=primary.selected).to_numpy();changed=(z[other][:,3]!=z['eig'][:,3])
        compare.append(dict(versus=other,changed_history=diff.sum(),changed_Ibc=sum(diff&(Y[sp]==2)),changed_calls=changed.sum(),
                changed_Ibc_calls=sum((z[other][:,3]==2)!=(z['eig'][:,3]==2))))
    print(table(compare,'personalization').to_string(index=False))
    # Verify actual replay with measurements masked, truncated streams and shifted receipt times.
    for arm in ['eig','prior','shuffle','ext','day1_eig','day3_eig','cap180_eig','r111','r001','r110']:
        m=v[v.arm==arm].set_index('oid');key=arm.split('_')[-1]
        delay=1 if arm.startswith('day1') else 3 if arm.startswith('day3') else 0
        for oid in p.index[::11]:
            a=curves[oid][0];sec=cost[oid];b=banks[p.at[oid,'fold'],key if key in ('shuffle','ext') else 'sparse' if key.startswith('r') and key[2]=='1' else 'base']
            def replay(u):return choose(u,sec[:len(u)],b,key,delay,arm.startswith('cap180'))[0]
            j=np.fromstring(m.at[oid,'selected'],dtype=int,sep=' ')
            np.testing.assert_array_equal(j,replay(a));u=a.copy();u[u[:,4]!=0,2]=1.e8
            np.testing.assert_array_equal(j,replay(u));checks+=2
            for i in set([1,len(a)//2,len(a)-1]+list(j[1:])):
                if not 0<i<len(a):continue
                u=a[:i+1].copy();u[i,2:]=[np.nan,1.,1.]
                if delay:u[1:][u[1:,0]+delay>u[-1,0],2]=np.nan
                np.testing.assert_array_equal(j[j<=i],replay(u));checks+=1
    print('History and masking checks',checks)
    table([dict(checks=checks,information_checks=len(d))],'invariants')
if __name__=='__main__':check()
