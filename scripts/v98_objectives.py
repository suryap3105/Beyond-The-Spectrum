"""Matched neural head experiments with in-loss prior adjustment and supervised contrastive learning."""
import numpy as np
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import make_pipeline
import torch
from torch import nn
from v98_protocol import SEED


class Network(nn.Module):
    def __init__(self,n,k):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32),nn.GELU())
        self.head=nn.Linear(32,k)

    def forward(self,x):
        features=self.encode(x)
        return self.head(features),features


def contrast(z,y):
    z=nn.functional.normalize(z,dim=1)
    logits=z@z.T/.15
    eye=torch.eye(len(z),dtype=torch.bool,device=z.device)
    same=(y[:,None]==y[None,:])&~eye
    logp=logits-torch.logsumexp(logits.masked_fill(eye,-torch.inf),dim=1,keepdim=True)
    size=same.sum(1)
    loss=-(logp.masked_fill(~same,0.).sum(1)/size.clamp_min(1))
    return loss.sum()/(size>0).sum().clamp_min(1)


class ObjectiveHead:
    def prepare(self,x):
        shape=x.shape
        flat=x.reshape(-1,shape[-1])
        vals=np.clip(self.scaler.transform(flat),-8,8)
        out=np.concatenate([vals,np.isfinite(flat)],axis=1)
        return out.reshape(*shape[:-1],-1).astype(np.float32)

    def fit(self,a,y,mode,classes,matching=None):
        torch.set_num_threads(1);torch.manual_seed(SEED)
        self.prior=np.bincount(y,minlength=len(classes))/len(y)
        self.tau=0. if mode=="neural_ce" else 1.
        self.scaler=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),RobustScaler()).fit(a[:,0])
        x=torch.from_numpy(self.prepare(a));labels=torch.tensor(y,dtype=torch.long)
        self.net=Network(x.shape[-1],len(classes))
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.015)
        adjustment=torch.from_numpy((self.tau*np.log(self.prior)).astype(np.float32))
        rng=np.random.default_rng(SEED)
        for _ in range(32):
            for indices in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/128))):
                draw=rng.integers(1,x.shape[1],size=len(indices))
                logits,z=self.net(x[indices,draw])
                loss=nn.functional.cross_entropy(logits+adjustment,labels[indices])
                if mode=="contrastive":loss=loss+.08*contrast(z,labels[indices])
                optimizer.zero_grad();loss.backward();optimizer.step()
        self.net.eval()
        return self

    def predict(self,a):
        support=np.isfinite(a).any(axis=(1,2))
        probs=[]
        with torch.inference_mode():
            for ix in range(0,len(a),128):
                batch=a[ix:ix+128]
                x=self.prepare(batch)
                z,_=self.net(torch.from_numpy(x.reshape(-1,x.shape[-1])))
                p=softmax(z.numpy()+self.tau*np.log(self.prior),axis=1)
                probs.append(p.reshape(len(batch),batch.shape[1],-1).mean(1))
        out=np.concatenate(probs);out[~support]=self.prior
        return out,support
