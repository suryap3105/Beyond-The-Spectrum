"""Training-only balancing and control matching. Preserve the chosen class mass and count a parent once."""
from views import *
TAGS=['uniform','transport','balance','both','thin','transport_thin','balance_thin','full']
EXTRA=['shared_only','matched','strict_start','strict_time','no_sparse_enrichment','equal_classes']
def covariates(h):
    return np.column_stack([h.year.values-2018,h.diffmaglim.values,h.med_depth.fillna(h.diffmaglim).values,
        np.log1p(h.nights.values),h.balance.values,np.log1p(h.span.values),h.fwhm.fillna(2).values,h.peak_mag.values])
COV=['year','discovery_depth','median_depth','log_nights','band_balance','log_span','seeing','peak_mag']
def bins(h):
    a=covariates(h)
    return np.column_stack([a[:,0],np.digitize(a[:,1],[19,19.5,20,20.5,21]),np.digitize(a[:,2],[19.5,20,20.5]),
        np.digitize(h.nights,[4,7,11,16]),np.digitize(h.balance,[.05,.25,.4]),
        np.digitize(h.span,[8,20,40,65]),np.digitize(a[:,6],[1.7,2.1,2.5,3.]),h.region,h.first_band.fillna(0)]).astype(int)
def rake(w,cov,goal):
    # Iterative, damped marginal calibration. No unsupported cell is fabricated.
    if not len(cov) or not len(goal):return w
    w=w/w.mean()
    for _ in range(7):
        for j in range(cov.shape[1]):
            desired=(np.bincount(goal[:,j],minlength=24)+2)/(len(goal)+48)
            got=(np.bincount(cov[:,j],weights=w,minlength=24)+2)/(w.sum()+48)
            w*=(desired/got)[cov[:,j]]**.45
            w=np.clip(w/w.mean(),.25,4)
    return w
def matching(h,y,q,ids):
    c=covariates(h)
    counts=np.zeros(len(ids))
    counts[q[ids]|(y[ids]==2)]=1.
    log=[]
    for j in np.flatnonzero(~q[ids]&(y[ids]==2)):
        p=ids[j]
        for cl,quota in [(0,2),(1,1)]:
            pool=np.flatnonzero((~q[ids])&(y[ids]==cl)&(c[ids,0]==c[p,0])&(abs(c[ids,2]-c[p,2])<=1.))
            dist=np.sum(((c[ids[pool],1:7]-c[p,1:7])/np.array([.8,.5,.6,.2,.85,1.]))**2,axis=1)
            dist+=.5*(h.region.values[ids[pool]]!=h.region.values[p])
            nearest=pool[np.argsort(dist,kind='stable')[:quota]]
            counts[nearest]+=1
            log.append(dict(case=h.index[p],target=B.CL[cl],wanted=quota,found=len(nearest),controls='|'.join(h.index[ids[nearest]])))
    return np.minimum(counts,4.),log
def weights(h,y,q,ids,tag,cov,goal):
    sparse=~q[ids];t=y[ids];z=cov[ids]
    w=np.ones(len(ids));logs=[]
    if tag=='shared_only':w[~h.old.values[ids]]=0
    elif tag=='strict_start':w[~h.strict_start.values[ids]]=0
    elif tag=='strict_time':w[~h.strict_time.values[ids]]=0
    elif tag=='matched':w,logs=matching(h,y,q,ids)
    mask=TAGS.index(tag) if tag in TAGS else 0
    if mask&1:w[sparse]=rake(w[sparse],z[sparse],goal)
    if mask&2:
        for cl in range(3):
            j=sparse&(t==cl)
            w[j]=rake(w[j],z[j],goal if mask&1 else z[sparse])
    adjust=w.copy()
    # The three class totals come from the relevant parent set, before creating augmented views.
    active=(w>0)
    totals=np.bincount(t[active],minlength=3)
    if tag=='matched':totals=np.bincount(t,minlength=3)
    target=np.sqrt(totals)
    if tag=='equal_classes':target=np.ones(3)
    if tag=='no_sparse_enrichment' or tag in TAGS or tag=='matched':
        for c in range(3):
            s=sparse&(t==c)
            if w[s].sum()>0:w[s]*=s.sum()/w[s].sum()
    if tag=='no_sparse_enrichment':
        # Sensitivity only. Restore the sparse fraction seen in the original release.
        for c in range(3):
            ref=(t==c)&h.original.values[ids];prop=np.mean(sparse[ref])
            s=sparse&(t==c)
            if w[s].sum()>0:w[s]*=prop*sum((~sparse)&(t==c))/((1-prop)*w[s].sum())
    w*=(target/np.bincount(t,weights=w,minlength=3))[t]
    w/=w[active].mean()
    assert np.isfinite(w).all() and np.all(w[active]>0)
    return w,adjust,logs
def diagnostics(h,y,q,ids,w,goal,tag,k):
    a=covariates(h)[ids];b=covariates(goal)
    sparse=~q[ids];summ=[];details=[]
    denom=np.maximum(np.std(a[sparse],axis=0),.001)
    for c in [-1,0,1,2]:
        active=sparse&(w>0)&((y[ids]==c) if c>=0 else True)
        weights=w[active]
        name=B.CL[c] if c>=0 else 'all'
        x=np.average(a[active],weights=weights,axis=0)
        reference=b.mean(axis=0) if c==-1 else a[sparse].mean(axis=0)
        for field,smd in zip(COV,(x-reference)/denom):
            details.append(dict(rotation=k,arm=tag,label=name,field=field,smd=smd))
        summ.append(dict(rotation=k,arm=tag,label=name,parents=len(weights),effective=weights.sum()**2/(weights@weights),
            target_n=len(b),max_weight=weights.max(),mean_abs_smd=np.mean(abs((x-reference)/denom)[:7])))
    return summ,details
