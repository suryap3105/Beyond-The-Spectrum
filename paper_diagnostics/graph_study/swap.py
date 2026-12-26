"""Swap one conditional probability at a time, preserving the dominant rare-class specialist."""
from common import *
import warnings
warnings.filterwarnings('ignore',message='Skipping features without any observed values')
def run():
    h,y,x,q,s=data();R=Record(h,y);ref=np.load(G/'comparison.npz')
    for k,tr,ca,th,te in rotations(h):
        pred,md=frozen(x,k);p=pred(x)
        for wgt in [False,True]:
            opts={}
            if wgt:
                w=1/np.sqrt(np.bincount(y[tr])[y[tr]])
                opts['extratreesclassifier__sample_weight']=w/w.mean()
            e=forest(k).fit(x[tr],y[tr],**opts).predict_proba(x)
            np.testing.assert_allclose(e[te],ref['ET_flat_weighted' if wgt else 'ET_flat'][te])
            suffix='_w' if wgt else ''
            # Coordinates are final calibrated probabilities for frozen and the forest leaf fractions for ET.
            for label,a,b in [('ETgate',e,p),('ETpair',p,e)]:
                for i in [0,1]:
                    other=1-i;v=np.zeros_like(p);v[:,i]=a[:,i]
                    v[:,2]=(1-v[:,i])*b[:,2]/(b[:,other]+b[:,2]).clip(1e-12)
                    v[:,other]=(1-v[:,i])-v[:,2]
                    v=v.clip(0,1);v/=v.sum(1,keepdims=True)
                    # gate_Ia = Ia vs rest, then Ibc vs II. gate_II = II vs rest, then Ibc vs Ia.
                    R.add(label+'_'+cls[i]+suffix,v,th,te)
            R.add('avg_probs'+suffix,(e+p)*.5,th,te)
    R.save('swap')
if __name__=='__main__':run()
