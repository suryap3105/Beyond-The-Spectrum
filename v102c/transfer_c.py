"""Exploratory development-only check of the single corrected peak-color feature and field transfer."""
import train_c as E
from metrics_c import *
def main():
    C.verify(R/'design_seal.json')
    E.init()
    h=E.h;q=E.q;y=E.y
    n0=len(y);a=dict(np.load(R/'features.npz'))
    E.x['model_peak']=np.column_stack([a['gr'],a['fit'][:,8]]).astype('f4')
    E.x['color_available']=np.column_stack([a['gr'],np.isfinite(a['fit'][:,8])]).astype('f4')
    assert np.array_equal(np.isfinite(a['fit'][:,8]),np.isfinite(a['anchored'][:,0]))
    def pred(name,roles0,seed):
        tr,ca,th,ix=roles0;splitcheck(roles0)
        model=E.fit_one(name,tr,seed)
        v=np.r_[ca,th,ix]
        raw=infer(name,model,E.x[name][v])
        par=T.calibrate(raw,y[v],q[v],len(ca),len(th),0)
        return score(raw[-len(ix):],par)
    roster=['gr','model_peak','color_available','gr_peak','observer','corrected','pair_corrected']
    fields=[];ci=[];fits=[]
    for label,block in [('fields',h.field.values[:MAIN].astype(int)%5),('sectors',np.floor(h.ra.values/72).astype(int)),('original',h.fold.values)]:
        n=len(block)
        out={k:np.full((n,4),np.nan) for k in roster}
        for k in range(5):
            g=(block-k)%5
            tr=np.flatnonzero(g>=2);ix=np.flatnonzero(g==0)
            z=(g==1)&(np.arange(n)<MAIN)
            ca=np.flatnonzero(z&h.calibration.values[:n]);th=np.flatnonzero(z&~h.calibration.values[:n])
            plan=(tr,ca,th,ix)
            if label=='original':
                plan=part(k)
                assert np.array_equal(ix,plan[3])
            for name in roster:
                out[name][ix]=pred(name,plan,105061+k if label=='original' else 109031+k)
        if label=='original':
            with np.load(R/'development.npz') as old:
                for k,v in out.items():
                    if k in old:assert np.allclose(old[k],v,rtol=0,atol=1.e-9)
        else:
            with np.load(U/(label+'.npz')) as old:
                for k in ['gr','observer']:assert np.allclose(old[k],out[k],rtol=0,atol=1.e-9)
        np.savez_compressed(R/(label+'.npz'),ids=h.index[:n].to_numpy(str),**out)
        for name,v in out.items():
            assert np.isfinite(v).all()
            j=~q[:n]
            fields.append(dict(split=label,key=name,**metric(y[:n][j],v[j])))
        ci+=draws(y[:n],out,~q[:n],label,roster,False)
        ci+=draws(y[:n],out,~q[:n],label,['model_peak','gr_peak'],False)
        print('Checked',label,flush=True)
    for rep in [30,*range(5,30)]:
        plan=part(rep);ix=plan[3];j=~q[ix]
        with np.load(F/f'rot{rep:02}.npz') as base:
            metas={}
            for k in roster:
                arr=base[k] if k in base else pred(k,plan,109000+rep)
                metas[k]=metric(y[ix][j],arr[j])
                if rep==30:fields.append(dict(split='temporal',key=k,**metas[k]))
            if rep<30:
                for ref in ['gr','model_peak']:
                    fits.append(dict(rep=rep-5,key='gr_peak',reference=ref,**{m:metas['gr_peak'][m]-metas[ref][m] for m in ['AP','recall','loss','FPR','low']}))
    dump(pd.DataFrame(fields),'transfer');dump(pd.DataFrame(ci),'transfer_paired');dump(pd.DataFrame(fits),'peak_refits')
    print(pd.DataFrame(fields).query("key in ['gr','gr_peak','model_peak','corrected','pair_corrected']").round(4)[['split','key','TP','FP','AP','loss']].to_string(index=False))
if __name__=='__main__':main()
