"""Hierarchical calibration, constrained operating points and coverage-aware assignment."""
import core_k as K
from core_k import *
from scipy.optimize import minimize
NO=np.nextafter(1.,2.)
MODES=['raw','legacy','affine','local','binary','partial']
FACTORS=['blend','partial','guard','more_inner']
def factors(raw):
    core=raw[:,1]+raw[:,2]
    return np.column_stack([core,raw[:,2]/np.maximum(core,1e-12)]).clip(1.e-12,1-1.e-12)
def fit_stage(z,y,groups,num):
    # Joint logistic fit. Group deviations are penalized toward the shared slope and offset.
    D0=np.column_stack([np.ones(len(y)),np.eye(num)[groups]]) if num else np.ones((len(y),1))
    design=np.column_stack([D0*z[:,None],D0])
    penalty=np.r_[2.5,np.full(num,18.),1.,np.full(num,10.)]
    center=np.zeros(len(penalty));center[0]=1.
    def objective(v):
        a=design@v;err=v-center
        return np.logaddexp(0.,a).sum()-y@a+.5*(penalty*err)@err,design.T@(expit(a)-y)+penalty*err
    bounds=[(.4,2.5)]+[(-.35,.35)]*num+[(-5,5)]+[(-2,2)]*num
    opt=minimize(objective,center,method='L-BFGS-B',jac=True,bounds=bounds,options=dict(maxiter=120,ftol=1.e-10))
    if not opt.success:raise RuntimeError(opt.message)
    mat=opt.x.reshape(2,num+1).T
    return mat[0]+mat[1:] if num else mat
def calibrator(raw,y,cell,well,mode):
    # Rows indexed by sparse/well and four contemporaneous color groups.
    res=np.zeros((8,2,2));res[:,:,0]=1.
    if mode=='raw':return res
    if mode=='legacy':
        res[:,:,0]=T.fitcal(raw,y,np.ones(len(y),bool),0,2)
        return res
    logits=logit(factors(raw))
    for j in range(2):
        keep=(y>=0) if j==0 else (y!=0)
        z=logits[keep,j];t=((y[keep]!=0) if j==0 else (y[keep]==2)).astype(float)
        g=cell[keep];b=well[keep].astype(int)
        if mode in ['local','affine']:
            res[:,j]=fit_stage(z,t,g,0)[0]
            if mode=='local':
                for k in range(4):
                    mask=g==k
                    if min(sum(t[mask]),sum(1-t[mask]))>=5:
                        res[[k,k+4],j]=fit_stage(z[mask],t[mask],g[mask],0)[0]
        elif mode=='partial':res[:,j]=np.tile(fit_stage(z,t,g,4),(2,1))
        elif mode=='binary':res[:,j]=np.repeat(fit_stage(z,t,b,2),4,axis=0)
        else:raise ValueError(mode)
    return res
def transform(raw,groups,well,mode,coef):
    if mode=='raw':return raw[:,:3].copy()
    if mode=='legacy':return T.predict(raw,0,2,coef[0,:,0].copy())
    a=coef[groups+well.astype(int)*4]
    c,r=expit(logit(factors(raw))*a[:,:,0]+a[:,:,1]).T
    return np.column_stack([1-c,c*(1-r),c*r])
def operating(y,v):
    t=(y==2);pos=t.sum();neg=len(y)-pos
    if not pos or not neg:return dict(cut=NO,positives=int(pos),negatives=int(neg),reason='absent_class')
    j=np.argsort(-v,kind='stable')
    last=np.r_[np.diff(v[j])!=0,True]
    tp=np.cumsum(t[j])[last];fp=np.cumsum(~t[j])[last];z=v[j][last]
    recall=tp/pos;fpr=fp/neg
    prec=.083*recall/(.083*recall+.917*fpr)
    valid=(fpr<=.02)&(prec>=.70)&(tp>0)
    passed=bool(valid.any())
    best=np.flatnonzero(valid)[np.argmax(tp[valid])] if passed else None
    rate=fpr<=.02;maxrec=recall[rate].max(initial=0.)
    why='qualified' if passed else ('no_true_in_budget' if maxrec==0 else 'precision_shortfall')
    first=np.flatnonzero(tp)[0]
    return dict(cut=float(z[best]) if passed else NO,positives=int(pos),negatives=int(neg),reason=why,
        fp_budget=int(np.floor(.02*neg)),fp_at_first_tp=int(fp[first]),max_recall_in_budget=maxrec,
        best_precision_in_budget=prec[rate].max(initial=0.),chosen_tp=int(tp[best]) if passed else 0,chosen_fp=int(fp[best]) if passed else 0)
def feasible(y,call):
    n=(y==2).sum();m=len(y)-n
    if not call.any():return True
    if min(n,m)==0:return False
    r=sum(call&(y==2))/n;f=sum(call&(y!=2))/m
    return f<=.02 and .083*r>=.70*(.083*r+.917*f)
def cuts(idx,t,s,cell,guard):
    main=operating(t,s)
    vals=np.full(4,main['cut']);rows=[dict(cell='pooled',support=len(set(idx)),borrowed=False,**main)]
    if not guard:return vals,rows
    for k in range(4):
        sel=cell==k
        local=operating(t[sel],s[sel])
        enough=len(set(idx[sel&(t==2)]))>=10 and len(set(idx[sel&(t!=2)]))>=100
        if enough:vals[k]=local['cut']
        rows.append(dict(cell=CELLS[k],support=len(set(idx[sel])),borrowed=not enough,**local))
    if not feasible(t,s>=vals[cell]):
        # Ignore tentative overrides if combined constraints fail. Never open an adequately supported failed cell.
        vals=np.where(vals>1,NO,main['cut'])
        if not feasible(t,s>=vals[cell]):vals[:]=NO
        rows[0]['pooled_guard']=True
    else:rows[0]['pooled_guard']=False
    assert feasible(t,s>=vals[cell])
    return vals,rows
def act(p,cell,cuts0):
    call=p[:,2]>=cuts0[cell]
    return np.column_stack([p,np.where(call,2,(p[:,1]>p[:,0]).astype(int))])
def route(pooled,split,name):
    if name=='pool':return pooled
    if name=='expert':return split
    if name=='blend':return .5*(pooled+split)
    raise ValueError(name)
def tag(view,kind='pool',mode='legacy',extra=0,guard=0):
    return f'{view}__{kind}__{mode}__{int(extra)}{int(guard)}'
def fact(i):
    return tag('gr_peak','blend' if i&1 else 'pool','partial' if i&2 else 'legacy',bool(i&8),bool(i&4))
BASE=fact(0);FIXED=fact(2);FULL=fact(15);TAGS=[fact(i) for i in range(16)]
def plans(rep,stage):
    # The fixed-score experiment is separate from all specialist interventions.
    views=VIEW if rep<5 or rep in [30,31] else MAIN_V
    for name in views:
        if stage=='fixed':
            if rep<5:
                for mode in MODES:
                    yield name,'pool',mode,0,0
                for mode in ['legacy','partial']:
                    for more,guard in [(0,1),(1,0),(1,1)]:
                        yield name,'pool',mode,more,guard
            else:
                for mode in ['legacy','partial']:
                    yield name,'pool',mode,0,0
                    if name in MAIN_V:yield name,'pool',mode,1,1
        elif name in MAIN_V:
            for kind in ['expert','blend']:
                for mode in ['legacy','partial']:
                    for more,guard in ([(0,0),(1,1),(1,0),(0,1)] if rep<5 else [(0,0),(1,1)]):
                        yield name,kind,mode,more,guard
            if rep<5 and name=='gr_peak':
                for mode in ['legacy','partial']:yield name,'explicit',mode,0,0
