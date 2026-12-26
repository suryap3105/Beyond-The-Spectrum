"""Generalized least squares. All intervals below are sensitivity envelopes."""
from common import *
from scipy.interpolate import BSpline
from scipy.linalg import solve_triangular

def fit(t,y,C,kind,errors):
    # errors has standard-normal innovations in columns. Use a single realization
    # of shared terms per trial through the joint Cholesky factor.
    e=np.sqrt(np.diag(C))
    if len(t)<8 or max(y/e)<5 or sum(y/e>=3)<3:return None
    good=t[y/e>=3]
    if min(good)>=max(good):return None
    grid=np.arange(np.ceil(t[1]*4)/4,t[-2],.25)
    if len(grid)<3:return None
    factor=np.linalg.cholesky(C)
    Y=np.column_stack((y,y[:,None]+factor@errors))
    chosen=np.ones(len(t),bool)
    if kind=='quadratic':
        index=np.argmax(np.where(y/e>=3,y,-np.inf))
        a=t[index]
        chosen=abs(t-a)<=18
        if chosen.sum()<5 or sum(chosen&(t<a))<2 or sum(chosen&(t>a))<2:return None
        grid=grid[(grid>=min(t[chosen]))&(grid<=max(t[chosen]))]
        if len(grid)<3:return None
        X=np.vander((t[chosen]-a)/18,3)
        G=np.vander((grid-a)/18,3)
    elif kind=='spline':
        knots=[k for k in [-5,10,25,40] if t[2]<k<t[-3]]
        if len(t)<=len(knots)+4:return None
        knots=[t[0]]*4+knots+[t[-1]]*4
        X=BSpline.design_matrix(t,knots,3).toarray()
        G=BSpline.design_matrix(grid,knots,3).toarray()
    elif kind=='split_gaussian':
        # Positive amplitude profiled at each peak and pair of rise/decay scales.
        curves=[]
        for rise in (6,10,16,24,32):
            for fall in (8,14,22,36,56,80):
                x=t[:,None]-grid
                curves.append(np.exp(-.5*(x/np.where(x<0,rise,fall))**2))
        X=np.concatenate(curves,axis=1)
    else:raise ValueError(kind)
    L=np.linalg.cholesky(C[np.ix_(chosen,chosen)])
    U=solve_triangular(L,X,lower=True)
    V=solve_triangular(L,Y[chosen],lower=True)
    if kind=='split_gaussian':
        norm=np.linalg.norm(U,axis=0)
        improve=np.maximum(0,(U/norm).T@V)
        index=np.argmax(improve,axis=0)
        peaks=grid[index%len(grid)]
        pred=U[:,index[0]]*improve[index[0],0]/norm[index[0]]
        df=len(t)-4
    else:
        if np.linalg.matrix_rank(U)!=U.shape[1]:return None
        beta=np.linalg.pinv(U)@V
        peaks=grid[np.argmax(G@beta,axis=0)]
        pred=U@beta[:,0]
        df=len(V)-X.shape[1]
    chi=float(np.sum((pred-V[:,0])**2)/df)
    ok=(peaks>grid[0])&(peaks<grid[-1])&(peaks>min(good))&(peaks<max(good))
    valid=peaks[1:][ok[1:]]
    return dict(optimum=peaks[0],goodness=chi,draws=valid,
                support=bool(ok[0] and len(valid)>=.60*errors.shape[1]))

def model_grid(n,b,time,scenarios,origin):
    t=time-origin
    errors=np.random.default_rng(7200+int(time[0])).standard_normal((len(t),128))
    fits=[]
    for name,(y,C) in scenarios.items():
        for kind in ['quadratic','spline','split_gaussian']:
            r=fit(t,y,C,kind,errors)
            record=dict(name=n,band=b,scenario=name,model=kind,n_days=len(t),best=None,reduced_chi2=None,
                        valid_trials=0,lo=None,hi=None,status='INSUFFICIENT_DATA',distribution=None)
            if r:
                record.update(best=round(float(origin+r['optimum']),6),reduced_chi2=round(r['goodness'],4),
                   valid_trials=len(r['draws']),distribution=json.dumps(Counter(str(round(float(origin+x),6))
                   for x in r['draws']),sort_keys=True),status='BOUNDARY_OR_UNSTABLE')
                if r['support']:
                    lo,hi=np.percentile(r['draws'],[5,95])
                    record.update(lo=round(float(origin+lo),6),hi=round(float(origin+hi),6),
                         status='LACK_OF_FIT' if r['goodness']>3 else 'EXPLORATORY')
            fits.append(record)
    return fits

def phases(out,fits,spectra):
    results=[]
    for inst in sorted({r['instrument'] for r in spectra}):
        group=[r for r in spectra if r['instrument']==inst]
        n=group[0]['name'];z=group[0]['z']
        start=min(r['start_mjd'] for r in group)
        end=max(r['stop_mjd'] or r['start_mjd'] for r in group)
        for band in ['c','o']:
            for scope in ('native','controls','all_stresses'):
                subset=[r for r in fits if r['name']==n and r['band']==band and
                  (r['scenario']==scope or (scope=='all_stresses' and r['scenario']!='native'))]
                ok=[r for r in subset if r['status']=='EXPLORATORY']
                bad=[r for r in subset if r['status']=='LACK_OF_FIT']
                methods=sorted(set(r['model'] for r in ok))
                # Stress settings can reveal instability. They cannot rescue a failed nominal fit.
                primary='controls' if scope=='all_stresses' else scope
                anchor={r['model'] for r in ok if r['scenario']==primary}
                support=len(anchor)>=2
                # Include possible but poorly fitting trials in the disclosed outer sensitivity set.
                envelope=ok+bad
                peak=[x for r in envelope for x in [r['lo'],r['hi']]]
                stress=[(s-t)/(1+v) for s in [start,end] for t in peak for v in [z-.005,z+.005]]
                results.append(dict(name=n,instrument=inst,band=band,scope=scope,clock_status=group[0]['status'],
                    methods='|'.join(methods),nominal_methods='|'.join(sorted(anchor)),n_fit=len(ok),n_poor=len(bad),n_unsupported=len(subset)-len(envelope),
                    early_mjd=min(peak) if peak else None,late_mjd=max(peak) if peak else None,
                    early_rest_days=round(min(stress),4) if stress else None,
                    late_rest_days=round(max(stress),4) if stress else None,
                    status='EXPLORATORY' if support else 'INSUFFICIENT_SUPPORT',approved=False))
    table(out/'phases.csv',results)
    return results
