"""Distance/extinction sensitivity and leave-window-out red-band SALT2 predictions."""
import numpy as np
from numba import njit
from physics import dl,salt_flux,tables
from math import log10,log,exp,sqrt
from scipy.special import logsumexp

@njit(cache=True)
def ia_grid(salt,t,x,c,z,a):
    # Separate distance prior from the photometry. Redshift error combines velocity and measurement floors.
    result=np.zeros((81,7))
    k=0
    dz=np.hypot(.001*(1+z),.01*z)
    for rz in (-1,0,1):
        red=min(.4999,max(.00015,z+rz*dz))
        dm=25.+5*log10(dl(red)/3.085677581491367e24)
        for shift in (-2.,0.,2.):
            for step in (-.08,0.,.08):
                colour=min(.999,max(-.5,c+step))
                for dx in (-.7,0.,.7):
                    stretch=min(4.,max(-4.,x+dx))
                    aa,ay,bb,by,yy,y2=0.,0.,0.,0.,0.,0.
                    for day,b,v,w in a:
                        phase=(day-t-shift)/(1+red)
                        f=salt_flux(salt,int(b),red,phase,stretch,colour)
                        if b==1 and 12<=phase<=38:
                            bb+=w*f*f
                            by+=w*f*v
                            y2+=w*v*v
                        else:
                            aa+=w*f*f
                            ay+=w*f*v
                            yy+=w*v*v
                    amp=max(1.e-15,(ay+by)/max(1.e-20,aa+bb))
                    pred=max(0.,ay/max(1.e-20,aa)) if aa>.05*(aa+bb) else amp
                    prior=rz*rz+(shift/2.)**2+(dx/.7)**2+(step/.08)**2
                    phot=max(0.,yy+y2-amp*(ay+by))
                    standard=10.635-2.5*log10(amp)+.14*stretch-dm
                    result[k,0]=prior+phot/sqrt(len(a))
                    result[k,1]=standard-3.1*colour
                    result[k,2]=standard-2.0*colour
                    result[k,3]=standard-4.1*colour
                    result[k,4]=log(1+max(0.,y2-2*by*pred+bb*pred*pred)/sqrt(len(a)))
                    result[k,5]=(by-pred*bb)/sqrt(max(bb,1.e-20))
                    result[k,6]=phot
                    k+=1
    return result

def analyze(a,row,peak_ujy):
    s=ia_grid(tables()[0],row['salt_epoch'],row['salt_x1'],row['salt_colour'],row['salt_z'],a)
    # SALT2 x0 was profiled on peak-normalized flux. Restore microJy before using the magnitude relation.
    s[:,1:4]-=2.5*np.log10(peak_ujy)
    logw=-s[:,0]/2
    logw-=logsumexp(logw)
    w=np.exp(logw)
    mu=w@s[:,1]
    out={'distance':mu+19.3,'distance_sd':np.sqrt(w@((s[:,1]-mu)**2)),
        'extinction_range':abs(w@(s[:,2]-s[:,3])),'secondary_residual':w@s[:,4],
        'secondary_excess':w@s[:,5],'fit_cost':np.log1p((w@s[:,6])/len(a))}
    # Marginalize three alternative colour coefficients with intrinsic scatter.
    for scale in [.2,.4]:
        resid=(s[:,1:4]+19.3)/scale
        out['closure_'+str(scale)]=-2*(logsumexp(logw[:,None]-.5*resid**2)-log(3))
    # Local linear regression estimates a red-band shoulder even for irregular cadence.
    days=(a[:,0]-row['salt_epoch'])/(1+row['salt_z'])
    for j in range(2):
        t=days[a[:,1]==j]
        y=a[a[:,1]==j,2]
        weight=a[a[:,1]==j,3]
        levels=[]
        for mid in [0,10,17,25,33,41,55]:
            delta=(t-mid)/5
            u=np.exp(-.5*delta**2)*weight
            val=np.nan
            if len(t) and np.abs(delta).min()<1.6 and u.sum()>1:
                a0=u.sum()
                a1=u@delta
                a2=u@np.square(delta)+a0*.25
                val=(a2*(u@y)-a1*(u@(delta*y)))/(a0*a2-a1*a1)
            out[f'b{j}_{mid}']=val
            levels.append(val)
        out[f'curve{j}']=levels[3]-.5*(levels[2]+levels[4])
        out[f'fade{j}']=levels[1]-levels[4]
        out[f'slope_change{j}']=levels[4]-levels[2]-(levels[2]-levels[0])
    out['colour_knee']=out['curve1']-out['curve0']
    return out

