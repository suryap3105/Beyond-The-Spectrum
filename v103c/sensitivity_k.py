"""Post-design study of rare-class loss and monotone probability adjustment. Never tunes on control outcomes."""
from apply_k import *
from metrics_k import draws,bounds
from report_k import precision,fixed_fpr
def ll(y,p):
    z=-np.log(p[np.arange(len(y)),y].clip(1.e-12))
    return np.r_[z.mean(),[z[y==k].mean() for k in range(3)]]
def correction(rep,name,a,legacy):
    ca=a['cal'];th=a['cut'];ix=a['test'];n=len(ca)
    allidx=np.r_[ca,th,ix]
    raw=a[name][np.searchsorted(a['pos'],allidx)]
    y=K.y[ca];gc=K.cell[allidx];well=K.binary[allidx]
    l=calibrator(raw[:n],y,gc[:n],well[:n],'legacy')
    old=transform(raw,gc,well,'legacy',l)
    cutoff=operating(K.y[th],old[n:n+len(th),2])['cut']
    base=act(old[-len(ix):],gc[-len(ix):],np.full(4,cutoff))
    assert np.allclose(base,legacy,atol=1.e-9,rtol=0)
    z=logit(old[:,2].clip(1.e-12,1-1.e-12))
    theta=fit_stage(z[:n],(y==2).astype(float),gc[:n],4)
    def convert(p,g):
        u=theta[g]
        return expit(logit(p.clip(1.e-12,1-1.e-12))*u[:,0]+u[:,1])
    def adjust(p,g,w):
        c=(1-w)*p[:,2]+w*convert(p[:,2],g)
        return np.column_stack([p[:,:2]*(1-c[:,None])/p[:,:2].sum(1)[:,None].clip(1.e-12),c])
    def mapped(w):
        if cutoff>1:return np.full(4,NO)
        return (1-w)*cutoff+w*convert(np.full(4,cutoff),np.arange(4))
    # Exploratory correction. Select step using calibration parents only. Preserve the original calls by mapping their boundaries.
    start=ll(y,old[:n]);best=start[0];weight=0.
    for step in np.linspace(.05,1.,20):
        v=ll(y,adjust(old[:n],gc[:n],step))
        if v[0]<best and (v-start)[1:].max()<=.025:
            weight=step;best=v[0]
    variants={'base':base}
    for label,w in [('ibc_only',1.),('limited',weight)]:
        v=act(adjust(old[-len(ix):],gc[-len(ix):],w),gc[-len(ix):],mapped(w))
        assert np.array_equal(v[:,3],base[:,3])
        variants[label]=v
    return variants,weight
def run():
    K.init();C.verify(R/'fixed_seal.json')
    rows=[];summary=[];pred={};params=[];decomp=[];pair=[]
    for rep in range(30):
        a=load(rep,'pool');ix=a['test']
        with np.load(F/f'fixed{rep:02}.npz') as b:baseline={k:v[:len(ix)] for k,v in zip(b['keys'],b['outputs'])}
        for name in MAIN_V:
            xs,w=correction(rep,name,a,baseline[tag(name)])
            xs['partial']=baseline[tag(name,'pool','partial')]
            params.append(dict(view=name,rotation=rep,weight=w))
            for method,out in xs.items():
                if rep<5:
                    pred.setdefault(name+'_'+method,np.full((N,4),np.nan))[ix]=out
                else:
                    j=~K.q[ix]
                    m=metric(K.y[ix][j],out[j]);prev=metric(K.y[ix][j],xs['base'][j])
                    rows.append(dict(rep=rep-5,view=name,method=method,**{k:m[k]-prev[k] for k in ['loss','balanced','ECE','AP','recall']}))
    for name in MAIN_V:
        temp={key[len(name)+1:]:v for key,v in pred.items() if key.startswith(name+'_')}
        pair+=[dict(view=name,**r) for r in draws(K.y,temp,~K.q,'sparse',['base','ibc_only','limited','partial'],False)]
        for group in ['sparse','well','combined','unpaired','repeat_sparse']:
            ix=K.group_masks()[group]
            truth=K.y[ix]
            for method,v in temp.items():
                m=metric(truth,v[ix])
                summary.append(dict(view=name,method=method,group=group,**m,**precision(m),**fixed_fpr(truth,v[ix])))
                for k,label in enumerate(B.CL):
                    i=truth==k
                    u=v[ix][i];ok=u[:,3]==k
                    decomp.append(dict(view=name,method=method,group=group,truth=label,n=sum(i),correct=sum(ok),loss=-np.log(u[:,k].clip(1.e-12)).mean(),
                                       prob_own=u[:,k].mean(),prob_ibc=u[:,2].mean(),called_Ia=sum(u[:,3]==0),called_II=sum(u[:,3]==1),called_Ibc=sum(u[:,3]==2)))
    dump(pd.DataFrame(decomp),'classes');dump(pd.DataFrame(summary),'sensitivity')
    dump(pd.DataFrame(rows),'sensitivity_refits');dump(pd.DataFrame(params),'step_size');dump(pd.DataFrame(pair),'sensitivity_paired')
    np.savez_compressed(R/'sensitivity.npz',**pred)
    print(pd.DataFrame(summary).query("group=='sparse'")[['view','method','TP','FP','AP','loss','balanced','ECE']].round(4).to_string(index=False))
if __name__=='__main__':run()
