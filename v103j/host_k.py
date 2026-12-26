"""Rebuild historical distance proxies. Public before trigger and live delivery are separate flags."""
from base_k import *
from glade_k import gal
from acquire_j import sky
from scipy.spatial import cKDTree
from scipy.special import ndtri
from arnett_j import bank,C
from scipy.stats import qmc
import io
def build(h):
    b=pd.read_csv(R/'v102s/results/hosts.csv',low_memory=False).set_index('object_id').loc[h.index]
    assert b.cohort.eq('development').all()
    text=[l for l in gal().splitlines() if l and not l.startswith('#')]
    g=pd.read_csv(io.StringIO('\n'.join([text[0]]+text[3:])),sep='\t').rename(columns={'RAJ2000':'ra','DEJ2000':'dec'})
    assert 100000<len(g)<400000 and g.z.between(.003,.12).all()
    tree=cKDTree(sky(g));out=[]
    for displacement in [0,1,-1,2,-2]:
        hh=h.assign(ra=(h.ra+displacement*.5)%360)
        delta,i=tree.query(sky(hh),k=2);dist,other=(delta*206265).T
        cand=g.iloc[i[:,0]].copy();cand.index=h.index
        # No host substitution in the face of redshift disagreement.
        ok=(dist<=5)&(other>20)&(h.trigger>=58331)&(cand.Flag2==3)
        out.append(dict(offset=displacement*.5,positions=len(h),unique=sum(ok),sparse=sum(ok&~h.quality)))
        if displacement==0:
            d=cand;d['sep']=dist;d['rival']=other;d['plausible']=ok
    table(out,'chance')
    accept=(b.accepted&b.distance_available&~b.discordant.fillna(False).astype(bool)&(b.release_bound<h.trigger)&b.ze.gt(0))
    conflict=d.plausible&b.z.notna()&((d.z-b.z).abs()>np.maximum(.003,3*b.ze))
    delta=np.linalg.norm(sky(b)-sky(d),axis=1)*206265
    new=d.plausible&~conflict&~accept&(b.galaxy.isna()|(delta<2))&~b.discordant.fillna(False).astype(bool)
    avail=(accept|new)&~conflict
    live=accept&~conflict&b.live_eligible&(b.association_receipt_mjd<=h.trigger)
    a=pd.DataFrame(dict(oid=h.index,z=b.z.where(accept,d.z).where(avail),ze=b.ze.where(accept,.0015).where(avail),source=b.source.where(accept,'GLADE3').where(avail,'none'),orig=accept,added=new,conflict=conflict,available=avail,live=live,sep=d.sep,glade_z=d.z,glade_id=d.PGC,glade_flag=d.Flag2,glade_candidate=d.plausible,assoc=b.assoc_weight,release_bound=b.release_bound.where(accept,58331),association_receipt=b.association_receipt_mjd))
    assert (a.loc[avail,'release_bound']<h.trigger[avail]).all()
    print(pd.crosstab(~h.quality,a.source),sum(conflict),sum(live),flush=True)
    table(a,'hosts')
    return a
def integrate(d,e,mu=None,sig=None,seed=380):
    x,z,av,T,r2=bank(seed)
    if mu is not None:
        # transform the independent redshift Sobol coordinate to a Gaussian error model
        z=(mu+sig*ndtri(((z-.004)/.15).clip(1.e-7,1-1.e-7))).clip(.001,.35)
    dl=3.08567758e24*299792.458/70.*z*(1+.775*z-.274*z*z)
    i=np.arange(len(x));l=np.zeros(len(x))
    factors=[]
    for w,a,b in [(4722,3.30,1.19),(6339,2.29,.87)]:
        nu=(1+z)*C/(w*1e-8)
        amp=(1+z)*np.pi*2*6.62607e-27*nu**3/C**2/dl**2/(3631e-23*1e-11)*10**(-.4*(a*e+b*av))
        factors.append((4.79924e-11*nu,amp))
    for t,b,f,err in d:
        phase=(t-d[0,0])/(1+z);k=phase.astype(int);a=phase-k
        nu,amp=factors[int(b)]
        def at(j):return r2[j,i]/np.expm1(nu/T[j,i])
        pred=amp*((1-a)*at(k)+a*at(k+1))
        var=err**2+(.2*pred)**2
        l+=-.5*np.log(var)-2.5*np.log1p((pred-f)**2/(4*var))
    prior=x[:,0]<=0;w=softmax(l);bounded=softmax(l[prior]);center=bounded@x[prior];sd=np.sqrt(np.maximum(0,bounded@(x[prior]**2)-center**2))
    return dict(lfni=w@x[:,0],lv=w@x[:,1],bf=center[0],bv=center[1],bm=center[2],bsd=sd[0],vsd=sd[1],ess=1/(bounded@bounded),excess=w@(~prior),penalty=(l.max()-l[prior].max())/len(d),fit=-l[prior].max()/len(d))
def run():
    lock();h,y,sp,reference=load();h0=build(h)
    views=joblib.load(J/'views.joblib');rows=[]
    for i,o in enumerate(h.index):
        d=views[o]['H'];e=h.at[o,'MWEBV'];r=h0.loc[o];args=[('free',None,None)]
        if r.available:args+=[('archive',r.z,r.ze)]
        for name,z,se in args:
            a=integrate(d,e,z,se)
            if z is not None:
                dl=299792.458/70*z*(1+.775*z-.274*z*z)
                mag=27.5-2.5*np.log10(np.maximum(1.,d[:,2]))-np.where(d[:,1]==0,3.3,2.29)*e
                a['M']=mag.min()-25-5*np.log10(dl);a['Merr']=5/np.log(10)*se/z
            rows.append(dict(oid=o,branch=name,**a))
        if i%900==0:print(i,flush=True)
    f=table(rows,'physical')
    u=j.csv('grid');u=u[u.arm=='H'].set_index('oid').loc[h.index]
    np.testing.assert_allclose(f[f.branch=='free'].lfni,u.lfni,atol=1.e-6)
    assert f.bf.max()<=0
    print(f.groupby('branch')[['bf','ess','penalty']].median())
if __name__=='__main__':run()
