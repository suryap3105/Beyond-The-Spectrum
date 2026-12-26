"""Single-parent phase estimates and differential g-r observables. Observer frame."""
from base_j import *
from scipy.special import softmax
from views_j import ARMS
peak,rise,fall=np.array(np.meshgrid(np.arange(-24.,42.,2),[6.,11.,18.],[13.,24.,40.])).reshape(3,-1)
def phase(d):
    # Profile amplitude per band, class-independent broad prior including unknown time dilation.
    log=[];best=[]
    for b in range(2):
        q=d[d[:,1]==b]
        if len(q)<2:
            log.append(np.zeros_like(peak));best.append(np.nan);continue
        t=q[:,0]-d[0,0];f=q[:,2];err=np.hypot(q[:,3],.12*np.abs(f))
        dt=t[:,None]-peak
        a=np.exp(-.5*(dt/np.where(dt<0,rise,fall))**2)/err[:,None]
        amp=np.maximum(0,(f/err)@a)/(np.sum(a*a,axis=0)+(.15/max(1.,max(np.abs(f))))**2)
        L=-.5*np.sum((f[:,None]/err[:,None]-a*amp)**2,axis=0)-.5*(.15*amp/max(1.,max(np.abs(f))))**2
        log.append(L);mu=softmax(L)@peak
        best.append(mu if len(q)>=3 and t.min()<mu<t.max() else np.nan)
    w=softmax(log[0]+log[1]);mu=w@peak
    return dict(tpeak=mu,phase_sd=np.sqrt(w@((peak-mu)**2)),lag=best[0]-best[1],ratio=w@(rise/fall) if d[-1,0]-d[0,0]>mu>0 and len(d)>=4 else np.nan,edge=w@(np.abs(peak-8)>=30))
def epoch(d,night,b,e):
    q=d[(d[:,1]==b)&(np.floor(d[:,0])==night)&(d[:,2]>=3*d[:,3])]
    w=q[:,3]**-2;f=w@q[:,2]/w.sum()
    return w@q[:,0]/w.sum(),27.5-2.5*np.log10(f)-[3.30,2.29][b]*e,2.5/np.log(10)/np.sqrt(sum(w))/f
def features(d,e):
    ph=phase(d);c=V.pairs(d,e);p=c[c[:,2]<=.25]
    pos=d[d[:,2]>=3*d[:,3]]
    v=dict(n=len(d),ng=sum(d[:,1]==0),n_det=len(pos),span=np.ptp(d[:,0]),snr=np.median(d[:,2]/d[:,3]),brightness=27.5-2.5*np.log10(max(1.,d[:,2].max())),dust=e,npair=len(p),exact=False,**ph)
    for k in ['c0','e0','offset','phase','c1','e1','gap','dc','err_dc','dg','dr','err_g','err_r','diff','err_diff','curve','err_curve','dc_phase','dc_snr','c_peak']:v[k]=np.nan
    if not len(p):return v
    t,x,s,n,off=p[0];v.update(c0=x,e0=s,offset=abs(off),phase=t-ph['tpeak'])
    if len(p)==1:return v
    g=p[1:,0]-t;z=np.flatnonzero((g>=3)&(g<=5))
    wide=np.flatnonzero((g>=3)&(g<=30))
    if not len(wide):return v
    j=(z[0] if len(z) else wide[0])+1
    t1,y,r,m,off1=p[j];gap=t1-t;dc=(y-x)/gap;se=np.hypot(r,s)/gap
    v.update(c1=y,e1=r,exact=bool(len(z)),gap=gap,dc=dc,err_dc=se,dc_snr=dc/se,dc_phase=dc*np.tanh((t+.5*gap-ph['tpeak'])/np.hypot(5,ph['phase_sd'])))
    if t<=ph['tpeak']<=t1:v['c_peak']=x+dc*(ph['tpeak']-t)
    for b,name in enumerate('gr'):
        a1,f1,s1=epoch(d,n,b,e);a2,f2,s2=epoch(d,m,b,e)
        v['d'+name]=(f2-f1)/(a2-a1);v['err_'+name]=np.hypot(s1,s2)/(a2-a1)
    v.update(diff=v['dg']-v['dr'],err_diff=np.hypot(v['err_g'],v['err_r']))
    for a,b,c0,*_ in p[j+1:]:
        if a-t1<2:continue
        g2=a-t1;w=2/(gap+g2)*np.array([1/gap,-1/gap-1/g2,1/g2])
        v.update(curve=w@[x,y,b],err_curve=np.linalg.norm(w*[s,r,c0]));break
    return v
def run():
    lock();h,y,sp,_=load();views=joblib.load(D/'views.joblib');rows=[]
    for j,o in enumerate(h.index):
        cache={}
        for name,d in views[o].items():
            k=d.tobytes()
            if k not in cache:cache[k]=features(d,h.at[o,'MWEBV'])
            rows.append(dict(oid=o,arm=name,sparse=sp[j],**cache[k]))
    a=table(rows,'colors')
    print(a.groupby(['sparse','arm']).agg(n=('oid','size'),initial=('c0','count'),rate=('dc','count'),exact=('exact','sum'),curvature=('curve','count'),lag=('lag','count')))
if __name__=='__main__':run()
