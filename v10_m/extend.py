"""Exploratory, frozen follow-up. No access to case membership or test outcomes."""
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax,log_ndtr
from sample import R,J,C,PLAN,roles,usable
from policies import read
from learn import classifier
from light import shape

# Observer-frame onset before discovery, rise time, fading time, differential g evolution.
PARAM = np.array(np.meshgrid([2,5,10,15,22,35,55],[6,12,18,26],[8,16,30,65],
                             [-.012,.01,.032])).reshape(4,-1)
AGE,RISE,FALL,COLOR = PARAM


def curves(t,b):
    day = t[:,None]+AGE
    offset = day-RISE
    # Continuous rise to the peak and smooth exponential-like decline.
    rise = np.sin(np.pi/2*np.clip(day/RISE,0,1))**2
    decline = np.exp(-(np.hypot(np.maximum(offset,0),4)-4)/FALL)
    return rise*decline*np.exp(-.921*COLOR*offset*(b[:,None]==0))


def constraints(d,l):
    t,b,f,e = d.T
    t = t-t[0]
    phi = curves(t,b)
    keep = []
    if len(l):
        assert l[:,0].max()<0 and l[:,2].min()>0
        for day in np.unique(np.floor(l[:,0])):
            for j in [0,1]:
                subset = l[(np.floor(l[:,0])==day)&(l[:,1]==j)]
                if len(subset):
                    keep.append(subset[subset[:,2].argmin()])
    lim = np.asarray(keep).reshape(-1,3)
    lt,lb,lf = lim.T
    template = curves(lt,lb)
    chi,logp = np.zeros((2,len(AGE)))
    amp = []
    for band in (0,1):
        mask = b==band
        a = phi[mask]
        w = 1/(e[mask]**2+(.1*f[mask])**2)
        scale = ((w*f[mask])@a/np.maximum(w@(a*a),1.e-10)).clip(0,None)
        amp.append(scale)
        chi += w@((f[mask,None]-a*scale)**2)
        sel = lb==band
        # Approximate 5-sigma detection limit. Condition on fitted amplitudes.
        mu = template[sel]*scale
        logp += log_ndtr((lf[sel,None]-mu)/np.hypot(lf[sel,None]/5,.1*mu)).sum(0)
    var = np.vstack([PARAM,RISE-AGE,RISE+FALL,np.log1p(amp[0]),np.log1p(amp[1]),
                     np.log1p(amp[0])-np.log1p(amp[1])])
    row = dict(nlim=len(lim),last_limit=max(lt,default=-99),depth_ratio=0.,tight=0)
    if len(lim):
        ratio = f[0]/lf
        row.update(depth_ratio=ratio.max(),tight=sum((ratio>1)&(lt>=-7)&(lb==b[0])))
    for tag,score in [('free',-.5*chi),('bound',-.5*chi+logp)]:
        w = softmax(score)
        for param,name in zip(var,['age','rise','decay','redden','peak_day','width','g','r','gr']):
            val = w@param
            row[tag+'_'+name] = val
            row[tag+'_'+name+'_sd'] = np.sqrt(w@(param-val)**2)
        row[tag+'_chi'] = w@chi/len(t)
        row[tag+'_entropy'] = -(w@np.log(w.clip(1.e-50)))
    row['penalty'] = (-.5*chi).max()-(-.5*chi+logp).max()
    return row


def extend(out):
    h,Y,sp,_,ids,m = read(out)
    p,y = h[sp],Y[sp]
    assert np.array_equal(h.index,np.load(R/'v102c/results/features.npz')['ids'][:len(h)])
    limits = joblib.load(R/'v102s/results/limits.joblib')[:len(h)]
    base = joblib.load(J/'views.joblib')
    streams = joblib.load(C/'streams.joblib')
    visits = pd.read_csv(out/'visits.csv').query("arm=='H'").set_index('oid')
    costs = {o:g.sort_values('index').cost.to_numpy() for o,g in
             pd.read_csv(C/'timed_events.csv').groupby('object_id')}
    features = []
    receipt = []
    for i,o in enumerate(h.index):
        v = base[o]['H']
        if sp[i]:
            a,l = streams[o]
            assert np.array_equal(limits[i],l)
            last = int(visits.at[o,'selected'].split()[-1])
            sel = np.flatnonzero((a[:,0]>=a[last,0]+3)&(a[:,0]<=a[0,0]+90))[:4]
            q = a[sel]
            more = q[(q[:,4]==0)&np.isfinite(q[:,2]),:4]
            sec = costs[o][sel]
            late = a[(a[:,0]<=a[0,0]+90)&(a[:,4]==0)&np.isfinite(a[:,2]),:4]
            receipt.append(dict(oid=o,attempts=len(q),received=len(more),unknown=np.isnan(sec).sum(),
               cost=np.nansum(sec),indices=' '.join(map(str,sel))))
        else:
            late = base[o]['dense']
            more = late[late[:,0]>=v[-1,0]+3][:4]
        cache = {}
        for arm,d in [('H',v),('plus4',np.vstack([v,more])),('all90',late)]:
            if d.tobytes() not in cache:
                cache[d.tobytes()] = dict(usable=usable(d),**constraints(d,limits[i]),**shape(d))
            features.append(dict(arm=arm,oid=o,**cache[d.tobytes()]))
        if i%1000==0:
            print('Constrained histories',i,flush=True)
    pd.DataFrame(receipt).to_csv(out/'follow_cost.csv',index=False)
    pd.DataFrame(features).to_csv(out/'constrained.csv',index=False,float_format='%.12g')


def predict(out):
    h,Y,sp,_,ids,m = read(out)
    p,y = h[sp],Y[sp]
    f = pd.read_csv(out/'constrained.csv')
    z = {k:g.set_index('oid').loc[h.index] for k,g in f.groupby('arm')}
    results,details = {},[]
    for k in range(5):
        tr,cal,th,test = roles(k,h)
        ca0,th0,te = (np.flatnonzero(p.index.isin(h.index[u])) for u in (cal,th,test))
        vi = pd.read_csv(R/'v101_102k/visits.csv').query("arm=='H'").set_index('oid').loc[ids].idx
        a = np.load(R/'v101_102k/scores.npz')['p'+str(k)][vi,2] >= np.load(J/'frozen.npz')['cut'+str(k)]
        assert np.array_equal(a[te],m['H'][te,3]==2)
        for arm,g in z.items():
            ok = g.usable.values[sp]
            ca = ca0[ok[ca0]]
            neg = th0[ok[th0]&~a[th0]&(y[th0]!=2)]
            for family in ('free','bound'):
                cols = [c for c in g if c not in ('arm','usable') and
                    (family=='bound' or not (c.startswith('bound_') or c in
                        ('nlim','last_limit','depth_ratio','tight','penalty')))]
                x = g[cols].fillna(-999).to_numpy(float)
                s = classifier(x[tr],Y[tr],x[sp],PLAN['seed']+19*k)
                score = ((s-s[ca].mean(0))/np.maximum(s[ca].std(0),.05)).min(1)
                pool = np.r_[neg,ca[(y[ca]!=2)&~a[ca]]]
                top = max(score[pool])
                high = np.sort(score[neg])[::-1][int(.02*len(neg))]
                key = family+'_'+arm
                values = np.c_[score,ok&(score>top),ok&(score>high),ok]
                results.setdefault(key,np.zeros_like(values))[te] = values[te]
                details.append(dict(key=key,fold=k,top=top,high=high,negatives=len(pool)))
        print('Constrained rotation',k,flush=True)
    pd.DataFrame(details).to_csv(out/'extension_fits.csv',index=False)
    np.savez_compressed(out/'constrained.npz',ids=ids,**results)
    calls = {k:v for k,v in np.load(out/'decisions.npz').items() if not k.startswith(('free_','bound_'))}
    h0 = m['H'][:,3]==2
    for key,v in results.items():
        calls[key+'__add'] = h0 | (v[:,1]>0)
        calls[key+'__confirm'] = h0 | ((m['expanded'][:,10]==1)&(v[:,2]>0))
        calls[key+'__reverse'] = h0 | ((v[:,1]>0)&(m['expanded'][:,4]==2))
        calls[key+'__sed'] = h0 | ((m['template_H'][:,10]==1)&(v[:,2]>0))
    np.savez_compressed(out/'decisions.npz',**calls)


if __name__=='__main__':
    from sample import D
    extend(D/'results')
    predict(D/'results')
