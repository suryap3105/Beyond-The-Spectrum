"""Observer-frame morphology and robust spectral evidence. No catalogue covariates."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sample import L, PLAN, histories, supplement, archive, usable


def shape(d):
    t,b,f,s = d.T
    assert len(t) and (s>0).all() and np.isfinite(d).all() and np.isin(b,[0,1]).all()
    t = t-t[0]
    det = f>=3*s
    peak = max(1,f.max())
    mag = 27.5-2.5*np.log10(np.maximum(f,s))
    err = 1.086*s/np.maximum(f,s)
    x = dict(n=len(t),span=t[-1],nights=len(np.unique(np.floor(d[:,0]))),peak=mag.min(),
             snr=np.max(f/s),frac_g=(b==0).mean(),sn3=det.sum(),rel_start=f[0]/peak,
             rel_end=f[-1]/peak,level=np.median(f)/peak,noise=np.median(s)/peak)
    points = []
    for j,band in enumerate('gr'):
        idx = np.flatnonzero((b==j)&det)
        points.append(idx)
        n = len(idx)
        x[band+'_n'] = n
        if not n:
            continue
        a,c,p = idx[0],idx[-1],idx[mag[idx].argmin()]
        for name,value in dict(peak=mag[p],start=mag[a],end=mag[c],tpeak=t[p],
                 span=t[c]-t[a],rise=mag[a]-mag[p],fade=mag[c]-mag[p],
                 width=np.ptp(t[idx][mag[idx]-mag[p]<=.5]),
                 rise_t=t[p]-t[a],fade_t=t[c]-t[p]).items():
            x[band+'_'+name] = value
        if t[c]-t[a]>=1:
            # Linear weighted trend and its significance, no extrapolation.
            w = 1/(err[idx]**2+.03**2)
            dt = t[idx]-np.average(t[idx],weights=w)
            den = np.dot(w,dt**2)
            beta = np.dot(w*dt,mag[idx])/den
            x[band+'_slope'] = beta
            x[band+'_sig'] = beta*np.sqrt(den)
            x[band+'_rms'] = np.sqrt(np.average((mag[idx]-np.average(mag[idx],weights=w)-beta*dt)**2,weights=w))
            for tag,l,r in [('rise',a,p),('fade',p,c)]:
                if t[r]-t[l]>=2:
                    x[band+'_'+tag+'_rate'] = (mag[r]-mag[l])/(t[r]-t[l])
            for day in (10,15,25):
                if t[c]>=t[p]+day:
                    k = idx[np.searchsorted(t[idx],t[p]+day)]
                    # Require data near this epoch, not interpolation across a seasonal gap.
                    if abs(t[k]-t[p]-day)<=4 and t[k]-t[k-1]<=8:
                        x[band+'_dm'+str(day)] = np.interp(t[p]+day,t[idx],mag[idx])-mag[p]
    if all(map(len,points)):
        x['peak_gr'] = x['g_peak']-x['r_peak']
        x['lag'] = x['r_tpeak']-x['g_tpeak']
    if 'g_slope' in x and 'r_slope' in x:
        x['slope_gr'] = x['g_slope']-x['r_slope']
    # One-to-one nearest simultaneous pairs. Pair assignment uses only the observed history.
    ties = sorted((abs(t[i]-t[j]),i,j) for i in points[0] for j in points[1] if abs(t[i]-t[j])<=1.)
    used, pairs = set(), []
    for _,i,j in ties:
        if i not in used and j not in used:
            used.update([i,j])
            pairs.append(((t[i]+t[j])/2,mag[i]-mag[j],np.hypot(err[i],err[j])))
    good = sorted(z for z in pairs if z[2]<=.25)
    x.update(pairs=len(pairs),precise=len(good),rate=0)
    if pairs:
        best = min(pairs,key=lambda z:z[2])
        x['color'],x['err'] = best[1:]
    if good:
        x['first_color'],x['last_color'] = good[0][1],good[-1][1]
        intervals = [(j[0]-i[0],i,j) for i in good for j in good if 3<=j[0]-i[0]<=30]
        if intervals:
            delta,l,r = max(intervals)
            x.update(rate=1,dc=r[1]-l[1],dc_rate=(r[1]-l[1])/delta,
                     dc_z=(r[1]-l[1])/np.hypot(r[2],l[2]))
    return x


class Templates:
    """Fixed equal-mass subsample of the upstream physical bank. Explicitly flag no support."""
    def __init__(self):
        z = np.load(L/'grid186.npz')
        rng = np.random.default_rng(186)
        ix = np.concatenate([rng.choice(np.flatnonzero(z['labels']==k),768,replace=False) for k in range(3)])
        self.bank = z['flux'][:,:,ix].astype(float)
        self.family = z['families'][ix]

    def __call__(self,d,ebv):
        t,b,f,s = d.T
        t = (t-t[0]).clip(0,90)
        i,j = t.astype(int),b.astype(int)
        a = self.bank[i,j]
        mu = np.where(t[:,None]==i[:,None],a,a+(t-i)[:,None]*(self.bank[np.minimum(i+1,90),j]-a))
        mu *= 10**(-.4*np.array([3.30,2.29])[j,None]*ebv)
        sig = np.hypot(s[:,None],.16*mu)
        ll = (-np.log(sig)-2.5*np.log1p(.25*((mu-f[:,None])/sig)**2)).sum(0)
        ll[~np.isfinite(ll)] = -np.inf
        vals = []
        for fam in ['Ia','II','Ibc','Ib','Ic','IcBL']:
            q = ll[~np.isin(self.family,['Ia','II']) if fam=='Ibc' else self.family==fam]
            n = np.isfinite(q).sum()
            vals.append(logsumexp(q)-np.log(n) if n else np.nan)
        ia,ii,cc = vals[:3]
        return dict(sed_ia=cc-ia,sed_ii=cc-ii,sed_cc=np.logaddexp(ii,cc)-ia,
                    sed_rest=cc-np.logaddexp(ia,ii),sed_ib=vals[3]-ia,sed_ic=vals[4]-ia,
                    sed_bl=vals[5]-ia)


def prepare(h,sp,out):
    archive(h,out)
    u, more = supplement(h,out)
    data = histories(h,sp,out)
    for oid,d in more.items():
        data[oid] = dict(H=d[:7],all30=d[d[:,0]-d[0,0]<=30],all90=d)
    rows = []
    bank = Templates()
    for oid,sets in data.items():
        cache = {}
        for arm,d in sets.items():
            key = d.tobytes()
            if key not in cache:
                x = shape(d)
                if oid in h.index:
                    x.update(bank(d,h.at[oid,'MWEBV']))
                cache[key] = x
            rows.append(dict(oid=oid,arm=arm,usable=usable(d),**cache[key]))
    t = pd.DataFrame(rows)
    t.to_csv(out/'features.csv',index=False,float_format='%.12g')
    print('Views prepared',len(t),flush=True)


if __name__=='__main__':
    from sample import roster,D
    h,_,sp,_ = roster()
    prepare(h,sp,D/'results')
