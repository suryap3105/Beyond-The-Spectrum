"""Construct subsets of actual measurements using donor cadence inside each training partition."""
from shared import *
OUT=R/'banks'
def splits(h,k):
    fold=h.fold.values
    if k<5:
        a=(fold==(k+1)%5)|(fold==(k+2)%5)
        b=fold==(k+3)%5
        c=fold==k
    elif k==5:
        a=h.year.le(2020).values;b=h.year.eq(2021).values;c=h.year.ge(2022).values
    elif k==6:
        a=(h.field%5>=2).values;b=(h.field%5==1).values;c=(h.field%5==0).values
    elif k==7:
        a=h.index==h.index;b=np.zeros(len(h),bool);c=b
    return a,b,c
def roles(h,k):
    a,b,c=splits(h,k)
    ids=[np.flatnonzero(j) for j in [a,b&h.calibration.values,b&~h.calibration.values,c]]
    splitcheck(ids)
    return ids
def subset(d,m):
    # Align detections by elapsed time from the recorded first exposure. Never simulate flux or uncertainty.
    t=d[:,0]-d[0,0]
    stamps=np.floor(d[:,0])
    left=np.ones(len(d),bool)
    keep=[]
    for night in np.unique(np.floor(m[:,0])):
        q=m[np.floor(m[:,0])==night]
        j=np.flatnonzero(left&np.isin(d[:,1],q[:,1]))
        if not len(j):continue
        delta=np.abs(t[j]-(q[:,0].mean()-m[0,0]))
        i=j[np.argmin(delta)]
        if delta.min()>5:continue
        use=(stamps==stamps[i])&np.isin(d[:,1],q[:,1])
        left[stamps==stamps[i]]=False
        for band in np.unique(d[use,1]):keep.append(np.flatnonzero(use&(d[:,1]==band))[0])
    keep=np.sort(np.array(keep,int))
    p=d[keep]
    if B.usable(p) and not V.qd(p) and len(p)<len(d):return keep
    return None
def run():
    OUT.mkdir(exist_ok=True)
    h=df(R/'parents.csv')
    bank=joblib.load(R/'stream.joblib')
    curves=[bank[k] for k in h.index]
    # Ranking has no access to truth, label date, host or model scores.
    year=h.year.values;depth=h.med_depth.fillna(h.diffmaglim).values
    q=h.quality.values;region=h.region.values;field=h.field.values
    cov=np.column_stack([depth/.55,h.diffmaglim.fillna(20)/.8,h.fwhm.fillna(2)/1.5])
    log=[]
    memo={}
    for k in range(8):
        t=roles(h,k)[0]
        features=np.full((len(h),68),np.nan,'f4');donor=np.full(len(h),-1,int)
        for j in t[q[t]]:
            pool=t[~q[t]&(year[t]==year[j])&(abs(depth[t]-depth[j])<=1)]
            dist=np.square(cov[pool]-cov[j]).sum(axis=1)+.45*(region[pool]!=region[j])+.55*(field[pool]!=field[j])
            for ix in np.argsort(dist,kind='stable')[:6]:
                i=pool[ix]
                if (j,i) not in memo:
                    selected=subset(curves[j],curves[i])
                    memo[j,i]=None if selected is None else (selected,B.summarize(curves[j][selected],h.MWEBV.values[j]))
                if memo[j,i] is None:continue
                sel,feature=memo[j,i];features[j]=feature;donor[j]=i
                log.append(dict(rotation=k,parent=h.index[j],donor=h.index[i],indices=' '.join(map(str,sel)),observations=len(sel),
                    donor_nights=h.nights.values[i],retained_nights=len(np.unique(np.floor(curves[j][sel,0]))),
                    same_field=field[i]==field[j],depth_gap=abs(depth[i]-depth[j])))
                break
        use=donor>=0
        assert np.isin(donor[use],t).all() and np.isin(np.flatnonzero(use),t).all()
        np.savez_compressed(OUT/f'views_{k}.npz',gr=features,donor=donor,tr=t)
        print(k,sum(use),'of',sum(q[t]),'dense training parents',flush=True)
    pd.DataFrame(log).to_csv(R/'donors.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    (R/'views.done').write_text(str(len(log)))
if __name__=='__main__':run()
