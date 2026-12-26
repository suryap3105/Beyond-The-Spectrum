"""Photon counting synthetic AB photometry, with luminosity-distance units carried explicitly."""
from base_n import *
from astropy.io import fits
from astropy.cosmology import FlatLambdaCDM
from scipy.interpolate import interp1d
import extinction
C=2.99792458e18 # Angstrom/s
MPC=3.085677581491367e24
def curves():
    out=[]
    for b in 'gri':
        text=uncompress('svo_'+b).decode()
        a=np.array(re.findall(r'<TD>\s*([-\d.Ee+]+)\s*</TD>',text),float).reshape(-1,2)
        assert np.all(np.diff(a[:,0])>0) and min(a[:,1])>=0
        out.append(a)
    return out
def template(n):
    v=loadfile(n)
    if n=='hsiao':
        with fits.open(io.BytesIO(v)) as f:
            a=f[0].data.copy().astype(float);h=f[0].header
            w,t=[h[f'CRVAL{i}']+(np.arange(h[f'NAXIS{i}'])+1-h[f'CRPIX{i}'])*h[f'CDELT{i}'] for i in [1,2]]
    else:
        z=np.loadtxt(io.BytesIO(v));t,i,c=np.unique(z[:,0],return_index=True,return_counts=True)
        assert np.all(np.diff(i)>0)
        if len(set(c))!=1:raise ValueError((n,c.min(),c.max()))
        w=z[:c[0],1]
        assert np.allclose(z[:,1].reshape(len(t),-1),w)
        a=z[:,2].reshape(len(t),-1)
    assert w.min()<=2800 and w.max()>=9800 and np.all(np.diff(w)>0) and np.all(np.diff(t)>0)
    grid=np.arange(2800.,9801.,10.)
    f=interp1d(w,a,axis=1)(grid);negative=np.mean(f<0)
    f=np.maximum(f,0.);q=(grid>=3000)&(grid<=9000)
    optical=np.trapz(f[:,q],grid[q],axis=1)
    peak=np.argmax(optical);phase=t-t[peak]
    return phase,grid,f/optical[peak],negative,t[peak]
def filters(w,obs,z,av):
    # Equation evaluated on rest wavelength grid. Integral of f_lambda*lambda R / (c integral R/lambda).
    dust=np.power(10.,-.4*av[:,None]*extinction.ccm89(w,1.,3.1)[None,:])
    ans=[]
    for c in obs:
        l=(1+z[:,None])*w;T=np.interp(l,c[:,0],c[:,1],left=0,right=0)
        den=np.sum(T/w,axis=1)
        assert np.all(den>0)
        mat=dust*T*w*(1+z[:,None])/(C*den[:,None])
        # A flat f_nu spectrum must give the same rest-frame density, times (1+z).
        flat=(T*w/(C*den[:,None]))@(C/w**2)
        np.testing.assert_allclose(flat,1.,rtol=1.e-10)
        ans.append(mat)
    return ans
def run():
    lock();obs=curves();raw=[];info=[]
    for label,c in zip('gri',obs):
        a,b=c.T
        raw.append(dict(band=label,n=len(a),lo=a.min(),hi=a.max(),pivot=np.sqrt(np.trapz(a*b,a)/np.trapz(b/a,a))))
    print(table(raw,'passbands'))
    for family,names in LIB.items():
        for n in names:
            t,w,X,neg,peak=template(n)
            info.append(dict(name=n,family=family,source_rows=len(t),lo=t[0],hi=t[-1],max_gap=max(np.diff(t)),negative=neg,peak=peak))
    print(table(info,'templates').round(3).to_string(index=False))
if __name__=='__main__':run()
