"""Apply each calibration to identical raw forecasts, retaining every no-call and failed cutoff."""
from calibrate_k import *
def load(rep,kind):
    with np.load(L/f'{kind}{rep:02}.npz') as b:return dict(b)
def compare(rep,stage):
    out=F/f'{stage}{rep:02}.npz'
    if out.exists():
        with np.load(out) as b:assert b['stamp'].item()==B.sha(R/'policy_seal.json')
        return
    a=load(rep,'pool');b=None if stage=='fixed' else load(rep,'split')
    if b is not None:assert np.array_equal(a['pos'],b['pos'])
    test=a['test'];ctrl=np.arange(N,len(K.ids)) if rep<5 else np.array([],int)
    dest=np.r_[test,ctrl]
    def at(j):return np.searchsorted(a['pos'],j)
    cases=list(plans(rep,stage))
    names=[];records0=[];log=[];probs=[];params=[];cutoffs=[]
    models={};cal={}
    for name,way,mode,more,guard in cases:
        key=tag(name,way,mode,more,guard);names.append(key)
        ids=a['cal2' if more else 'cal'];th=a['cut2' if more else 'cut']
        if (name,way) not in models:
            models[name,way]=b['explicit'] if way=='explicit' else route(a[name],b[name] if b is not None else None,way)
        raw=models[name,way]
        cache=(name,way,mode,more)
        if cache not in cal:
            cf=calibrator(raw[at(ids)],K.y[ids],K.cell[ids],K.binary[ids],mode)
            pv=transform(raw,K.cell[a['pos']],K.binary[a['pos']],mode,cf)
            assert np.isfinite(pv).all() and np.allclose(pv.sum(1),1,rtol=0,atol=1.e-8)
            cal[cache]=(cf,pv)
        cf,pv=cal[cache]
        tcut,rows=cuts(th,K.y[th],pv[at(th),2],K.cell[th],guard)
        val=act(pv[at(dest)],K.cell[dest],tcut)
        if not guard:
            assert feasible(K.y[th],pv[at(th),2]>=tcut[0])
        if way=='pool' and not more and not guard and mode=='legacy' and rep<32 and name!='model_peak':
            with np.load(D/'rotations'/f'rot{rep:02}.npz') as old:
                if name in old:assert np.allclose(old[name],val[:len(test)],rtol=0,atol=1e-9),(rep,name)
        probs.append(val);params.append(cf);cutoffs.append(tcut)
        if rep<5 or rep>=30:
            for entry in rows:log.append(dict(rep=rep,key=key,**entry))
            for g,grp in enumerate(['all']+CELLS):
                use=np.ones(len(test),bool) if g==0 else K.cell[test]==g-1
                if not use.any():continue
                active=tcut[K.cell[test[use]]]<=1
                truth=K.y[test[use]]==2
                v=val[:len(test)][use]
                records0.append(dict(rep=rep,key=key,cell=grp,n=len(v),Ibc=sum(truth),n_cal=len(ids),cal_Ibc=sum(K.y[ids]==2),
                       n_cut=len(th),cut_Ibc=sum(K.y[th]==2),infeasible=not active.any(),disabled=sum(~active),disabled_Ibc=sum(truth&~active),
                       calls=sum(v[:,3]==2),TP=sum(truth&(v[:,3]==2)),FP=sum(~truth&(v[:,3]==2)),
                       top_class_missed=sum(truth&(v[:,3]!=2)&(v[:,:3].argmax(1)==2))))
    if log:
        pd.DataFrame(log).to_csv(F/f'{stage}{rep:02}_cut.csv',index=False)
        pd.DataFrame(records0).to_csv(F/f'{stage}{rep:02}_calls.csv',index=False)
    tmp=out.with_suffix('.part.npz')
    np.savez_compressed(tmp,keys=names,outputs=np.stack(probs),coefficients=np.stack(params),cuts=np.stack(cutoffs),
                        ix=test,ctrl=ctrl,stamp=B.sha(R/'policy_seal.json'))
    tmp.replace(out)
    if rep<5 or rep%5==4:print(stage,rep,len(names),flush=True)
def run(stage):
    mark=R/f'{stage}_seal.json'
    if mark.exists():C.verify(mark);return
    base=R/('pool_seal.json' if stage=='fixed' else 'split_seal.json')
    C.verify(base)
    if stage=='special':C.verify(R/'fixed_seal.json')
    with ThreadPoolExecutor(2) as w:list(w.map(lambda i:compare(i,stage),[*range(5),30,31,*range(5,30),*range(32,42)]))
    C.lock(mark,[R/'policy_seal.json',base,*sorted(F.glob(stage+'*'))])
    print('Forecasts',stage,C.verify(mark))
if __name__=='__main__':
    C.verify(R/'design_seal.json')
    lock=R/'policy_seal.json'
    if not lock.exists():C.lock(lock,[R/'design_seal.json',P/'calibrate_k.py',P/'apply_k.py'])
    C.verify(lock);K.init()
    for stage in sys.argv[1:] or ['fixed','special']:run(stage)
