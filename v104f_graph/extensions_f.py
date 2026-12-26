"""Post-factorial diagnostic repairs. Measure the cost of altered priors and graph influence separately."""
from graph_f import *
def extra():
    h,Y,sp,ref,x,s,pts=source()
    y=Y[sp];ok=s.usable.to_numpy();z,u=channels(x,pts)
    holds=np.load(P/'cut_inputs.npz')
    for k in range(5):
        tr,ca,th,te=local_roles(h,sp,ok,k);idx=np.r_[ca,th,te];out={}
        orig=np.load(P/f'graph{k}.npz');assert np.array_equal(orig['idx'],idx)
        prior=np.sqrt(np.bincount(y[tr]))
        for key in ['g111110','self1110','g111010']:
            v=orig[key]*prior[None,:]
            v/=v.sum(1,keepdims=True)
            out['deweight_'+key]=v
            out['retemp_'+key]=temperature(v,y[idx],np.arange(len(ca)))[0]
        # Sparse posteriors use only a continuous property and its uncertainty, never a true class.
        order=np.argsort(holds['sid'+str(k)])
        f=np.vstack([holds['sparse'+str(k)][order],ref[sp][te,:3]])
        sh=scale(z,u,tr)[1][np.r_[th,te]]
        rc=sh[:,[0,1,9]].max(1);rd=sh[:,[4,5,7,8]].max(1)
        trust=np.sqrt(rc*rd)
        for name,net in [('main',orig[MAIN]),('debias',out['deweight_g111110'])]:
            w=net[len(ca):]
            rare=w[:,2]/(1-w[:,0]).clip(1e-12)
            hybrid=np.c_[f[:,0],(1-f[:,0])*(1-rare),(1-f[:,0])*rare]
            for label,b in [('replace',np.ones(len(f))),('half',np.full(len(f),.5)),('trust',trust)]:
                p=f+(hybrid-f)*b[:,None]
                out[name+'_'+label]=np.vstack([np.full((len(ca),3),np.nan),p])
        np.savez_compressed(P/f'extensions{k}.npz',idx=idx,**out)
if __name__=='__main__':extra()
