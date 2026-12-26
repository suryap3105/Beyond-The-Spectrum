"""Gate F planning simulation. No fitted estimators, scores, or held-out outcomes."""
from guard import *
from math import sqrt
import csv
from statistics import NormalDist

CENSUS='32a3aa6806f7198844e23d3341a868ac61f673e0'
def development(p,spec):
    for name in ['identity_check.json','training_clearance.csv']:
        assert git('show',CENSUS+':F/artifacts/'+name)==(OUT/name).read_bytes()
    info=json.loads((OUT/'identity_check.json').read_bytes())
    assert info['config_sha256']==CONFIG and hashes(info['outputs'])==info['outputs']
    f=pd.read_csv(OUT/'training_clearance.csv').set_index('manifest_row')
    a=roles()
    t=a.loc[f.index].copy()
    assert all(t[k].equals(f[k]) for k in ['role','survey','source'])
    assert set(t.role)==set(p['population']['training_roles']) and t.year.between(2017,2019).all()
    t=t[f.eligible].copy()
    z=t[t.survey.eq('ZTF')].copy()
    assert z.parent.is_unique and z.oid.is_unique and z.oid.notna().all()
    # Filter by parent before parsing any label. Never visit calibration/outer truth.
    truth={}
    for role in p['population']['training_roles']:
        ids=set(z.loc[z.role.eq(role),'parent'])
        filename=role+'_truth.csv'
        buf=check(R1/filename,spec['files'][filename]).splitlines()
        assert buf[0]==b'parent,label'
        for line in buf[1:]:
            key=line.split(b',',1)[0].decode().strip('"')
            if key not in ids:continue
            parent,label=next(csv.reader([line.decode()]))
            assert parent==key and parent not in truth
            assert label.startswith('SN I')
            truth[key]=int(label in {'SN Ib','SN Ic','SN Ic-BL','SN Ib/c'})
    assert set(truth)==set(z.parent)
    z['positive']=z.parent.map(truth)
    d=z.groupby('year').positive.agg(['size','sum']).rename(columns={'size':'parents','sum':'ibc'})
    d['controls']=d.parents-d.ibc
    save('development_anchor.csv',d.reset_index())
    folds=[]
    for s,e in p['selection']['folds_half_open']:
        v=z[z.start.ge(mjd(s))&z.start.lt(mjd(e))]
        folds.append(dict(start=s,end_exclusive=e,training=int((t.start+90<mjd(s)).sum()),
            validation=len(v),ibc=int(v.positive.sum()),controls=len(v)-int(v.positive.sum())))
    save('eligible_folds.csv',pd.DataFrame(folds))
    return dict(years=[int(y) for y in d.index],n=len(z),Ibc=int(z.positive.sum()),
        p=float(z.positive.mean()),N=int(d.parents.mean()+0.5),I=int(d.ibc.mean()+0.5),
        reference=info['reference'],eligible_development=len(t))

def wilson(k,n):
    z=NormalDist().inv_cdf(.975)
    ph=k/n
    a=ph+z*z/(2*n)
    b=z*sqrt(ph*(1-ph)/n+z*z/(4*n*n))
    den=1+z*z/n
    return max(0.,(a-b)/den),min(1.,(a+b)/den)

def lower(x,q):
    # Linear percentile across paired bootstraps.
    a=q*(len(x)-1)
    i=int(a)
    y=np.partition(x,(i,i+1),axis=0)
    return (1-(a-i))*y[i]+(a-i)*y[i+1]

def simulate(rng,anchor,c,scenario):
    N,I=anchor['N'],anchor['I']
    K=c['K']
    s,b=scenario['shared'],scenario['odds']
    p=anchor['p']
    q=b*p/(1-p+b*p)
    m=K-s
    u=K+m
    top=m*(1-q)
    gains=np.arange(0.,top-1e-10,c['gain_increment'])
    gains=np.r_[gains,top]
    prob=np.minimum(1.,q+gains/m)
    B,S,G,M=c['paired_draws'],c['synthetic_seasons'],len(gains),c['trials']
    accepted=np.zeros(G,dtype=int)
    empirical=np.zeros(G)
    undef=np.zeros(G,dtype=int)
    prefix=c['minimum_continuation_prefix']
    extended=0
    by_metric=np.zeros((3,G),dtype=int)
    qlo=c['lower_quantile']
    for j in range(M):
        T=np.zeros((2,B,G))
        R=np.zeros((2,B,1))
        den=np.zeros((B,G))
        for season in range(S):
            # Canonical parent positions: shared, reference-only, challenger-only, rest.
            # A fresh independent permutation orders each arm's top ten.
            y0=(rng.random(K)<q)
            y1=rng.random((m,1))<prob
            empirical+=y1.sum(axis=0)-y0[s:].sum()
            ref=rng.permutation(K)
            chal=rng.permutation(np.r_[0:s,K:u])
            L=prefix
            # Bootstrap on union and common next L ranks. Extend if any prefix fails to fill.
            w=rng.multinomial(N,[1./N]*(u+L)+[1.-(u+L)/N],size=B)
            def ranks(head):
                return np.r_[head,u:u+L]
            order=np.r_[rng.permutation(N-u)]
            while any((w[:,ranks(head)].sum(axis=1)<K).any() for head in (ref,chal)) and u+L<N:
                left=N-u-L
                more=rng.binomial(w[:,-1],1./left)
                w=np.column_stack((w[:,:-1],more,w[:,-1]-more))
                L+=1
                extended+=1
            # The rest are a uniform random subset with exactly the remaining positives.
            left_pos=I-int(y0.sum())-y1.sum(axis=0)
            assert left_pos.min()>=0 and left_pos.max()<=N-u
            ytail=order[:L,None]<left_pos
            y=np.vstack((np.broadcast_to(y0[:,None],(K,G)),y1,ytail)).astype(float)
            for arm,head,opposite in [(0,ref,np.r_[K:u]),(1,chal,np.r_[s:K])]:
                idx=ranks(head)
                if u+L==N:idx=np.r_[idx,opposite]
                count=w[:,idx]
                assert np.all(count.sum(axis=1)>=K)
                use=count*(np.cumsum(count,axis=1)<=K)
                T[arm]+=use.astype(float)@y[idx]
                R[arm,:,0]+=use.sum(axis=1)
            den+=w[:,:-1].astype(float)@y
            # Exact conditional coupling of the remaining positive bootstrap counts over gains.
            tail=N-u-L
            if tail:
                left=(left_pos-ytail.sum(axis=0)).astype(int)
                nleft=w[:,-1].copy()
                cum=np.zeros(B,dtype=int)
                lo=0
                for hi in np.unique(left):
                    assert lo<=hi<=tail
                    extra=rng.binomial(nleft,(hi-lo)/(tail-lo))
                    cum+=extra
                    nleft-=extra
                    den[:,left==hi]+=cum[:,None]
                    lo=hi
        assert np.all(T>=0) and np.all(T<=R) and np.all(R<=S*K) and np.all(T<=den)
        valid=(den>0)&(R[0]>0)&(R[1]>0)
        good=valid.all(axis=0)
        undef+=~good
        # Common denominators and integer cross-products preserve exact equalities.
        diff=(T[1]*R[0]-T[0]*R[1])/np.maximum(R[1]*R[0],1)
        recall=(T[1]-T[0])/np.maximum(den,1)
        enrich=diff*(S*N)/np.maximum(den,1)
        passed=np.vstack([lower(x,qlo)>0 for x in (100*diff,enrich,recall)])
        by_metric+=passed&good
        accepted+=passed.all(axis=0)&good
    ok=np.logical_and.accumulate((accepted/M>=c['target'])[::-1])[::-1]
    first=int(np.argmax(ok)) if ok.any() else None
    out=[]
    for i,g in enumerate(gains):
        count=int(accepted[i])
        low,high=wilson(count,M)
        out.append(dict(shared=s,reference_odds_multiplier=b,reference_probability=q,
             expected_reference_Ibc=K*q,expected_gain_per_season=g,ceiling=top,
             simulated_mean_gain=empirical[i]/(M*S),trials=M,successes=count,
             power=count/M,mc_low=low,mc_high=high,undefined_trials=undef[i],
             yield_pass=by_metric[0,i],enrichment_pass=by_metric[1,i],recall_pass=by_metric[2,i],
             first_sustained_80=i==first))
    return out,extended

def main():
    cfg,p,old,spec=require()
    c=cfg['power']
    assert c['K']==cfg['capacities']['primary']==p['primary']['capacity_per_UTC_trigger_year']
    assert c['paired_draws']==p['execution']['bootstrap']['draws']
    assert abs(c['lower_quantile']-(1-p['primary']['simultaneous_contrast_confidence'])/2)<1e-12
    anchor=development(p,spec)
    rng=np.random.Generator(np.random.PCG64(c['seed']))
    print(anchor,flush=True)
    files=['development_anchor.csv','eligible_folds.csv']
    plausible=min(anchor['I'],anchor['N']-anchor['I'])>=20 and anchor['N']>=52
    exports=[]
    extensions=0
    if plausible:
        for scenario in c['scenarios']:
            rows,extra=simulate(rng,anchor,c,scenario)
            extensions+=extra
            exports.extend(rows)
            print('finished',scenario,flush=True)
        files.append('power_grid.csv')
        save('power_grid.csv',pd.DataFrame(exports))
    write('power_receipt.json',dict(**code(),clearance_commit=CENSUS,anchor=anchor,feasible=plausible,
         prefix_extensions=extensions,outputs=hashes(files),
         truth_sources={k:spec['files'][k] for k in [x+'_truth.csv' for x in p['population']['training_roles']]}))
if __name__=='__main__':main()
