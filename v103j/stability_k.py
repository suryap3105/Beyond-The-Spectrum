"""Independent tree seeds, matched folds and a direct check on what noise does to derived rates."""
from train_k import *
def main():
    h,y,sp,ref,z,ix=setup();p=h[sp];t=y[sp];valid=ix['H']>=0
    old=np.load(D/'pred.npz');a=matrices(h,sp)
    a=a.iloc[:4*len(h)+len(p)].copy();u=a.iloc[:len(h)]
    out={};rows=[]
    for seed in [1709,2917,3187]:
        for k in range(5):
            tr,ca,th,te=roles(h,k);test=p.index.isin(h.index[te])&valid;cal=p.index.isin(h.index[ca])&valid
            prob=z['p'+str(k)][ix['H']];cut=z['cut'+str(k)]
            for mode in ['B','duplicate_out','only_measured','only_signal','uncut','compact']:
                use=tr
                if mode.startswith('only'):
                    keep=u.rate_strong if mode=='only_signal' else u.rate_any
                    use=tr[keep.to_numpy()[tr]]
                s=np.column_stack([build(a,y,use,c,mode,CONFIG[mode],mode in PRUNE,False,seed)[0] for c in [0,1]])
                beta=adjust(prob,s,t,cal)
                record(out,str(seed)+'__'+mode,len(p),test,apply(prob[test],s[test],beta,cut))
        print('seed',seed,flush=True)
    f=p.fold.to_numpy();quota=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    for seed in [713,1709,2917,3187]:
        for mode in ['B','duplicate_out','only_measured','only_signal','uncut','compact']:
            b=old['H__'+mode] if seed==713 else out[str(seed)+'__'+mode]
            rows.append(dict(seed=seed,mode=mode,**metrics(t,b),**frontier(t,b,f,p.index.to_numpy(str),quota)))
    r=table(rows,'seeds');print(r.groupby('mode').AP.agg(['min','mean','max']))
    np.savez_compressed(D/'seed_pred.npz',ids=p.index.to_numpy(str),**out)
if __name__=='__main__':main()
