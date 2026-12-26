"""Small irregular-sequence encoder with fold-local masked flux and subset consistency training."""
import joblib
import numpy as np
import torch
from torch import nn
from v98_protocol import CACHE, SEED

MAX_VISITS=40
DIM=64


def tokens(a):
    seq=np.zeros((MAX_VISITS,6),dtype=np.float32)
    count=min(len(a),MAX_VISITS)
    if not count:return seq
    selected=np.arange(len(a)) if len(a)<=MAX_VISITS else np.linspace(0,len(a)-1,MAX_VISITS).round().astype(int)
    t,b,f,e=a[selected].T
    scale=max(np.percentile(abs(f),80),np.median(e),1.)
    seq[:count]=np.column_stack((np.log1p((t-t[0]).clip(0))/5,np.log1p(np.diff(t,prepend=t[0]).clip(0))/3,
                2*b-1,np.arcsinh(f/scale),np.log1p(e/scale),np.ones(count)))
    return seq


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(6,DIM)
        self.pool=nn.Parameter(torch.zeros(1,1,DIM))
        layer=nn.TransformerEncoderLayer(DIM,4,128,dropout=.05,batch_first=True,activation="gelu",norm_first=True)
        self.stack=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(DIM)
        self.decode=nn.Linear(DIM,1)

    def forward(self,x,drop=None):
        valid=x[:,:,5]>0
        if drop is not None:valid=valid&~drop
        mask=~torch.cat((torch.ones((len(x),1),device=x.device,dtype=torch.bool),valid),dim=1)
        z=self.stack(torch.cat((self.pool.expand(len(x),-1,-1),self.input(x)),1),src_key_padding_mask=mask)
        return self.norm(z[:,0]),self.decode(z[:,1:]).squeeze(-1)


def learn(data,train_ids,unlabelled,seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model=Encoder()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    names=[k for k in train_ids if len(data[k]["full"])>=4]
    examples=[tokens(data[k]["full"]) for k in names]+[tokens(a) for a in unlabelled.values() if len(a)>=4]
    inputs=torch.from_numpy(np.stack(examples))
    rng=np.random.default_rng(seed)
    for _ in range(3):
        model.train()
        for indices in np.array_split(rng.permutation(len(inputs)),int(np.ceil(len(inputs)/96))):
            x=inputs[indices]
            valid=x[:,:,5]>0
            hidden=(torch.rand(valid.shape)<.25)&valid
            masked=x.clone();masked[:,:,3]=masked[:,:,3].masked_fill(hidden,0)
            representation,pred=model(masked)
            subset,_=model(masked,(torch.rand(valid.shape)<.18)&valid)
            loss=nn.functional.smooth_l1_loss(pred[hidden],x[:,:,3][hidden])+.05*(1.-nn.functional.cosine_similarity(representation,subset).mean())
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
    return model.eval()


def encode(model,x):
    output=[]
    with torch.inference_mode():
        for i in range(0,len(x),128):
            a=torch.from_numpy(np.stack(x[i:i+128]))
            output.append(model(a)[0].numpy())
    return np.concatenate(output)


def pretrain():
    import pandas as pd
    from v98_split import split
    from v98_protocol import ROOT,CL
    out=CACHE/"encoder";out.mkdir(parents=True,exist_ok=True)
    h=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")
    curves=joblib.load(CACHE/"curves.joblib")
    unlabelled=joblib.load(CACHE/"ssl_curves.joblib")
    for regime in ["full","unknown_z"]:
        for fold in [*range(10),-1]:
            path=out/f"{regime}_{fold}.pt"
            if path.exists():continue
            tr,cal,test=split(h,regime,fold)
            if set(unlabelled)&(set(h.index)|set(test)):raise ValueError("Unlabelled identity overlap")
            model=learn(curves,tr,unlabelled,SEED+fold+2)
            tmp=path.with_suffix(".partial")
            torch.save(dict(state=model.state_dict(),training=list(tr),unlabelled=list(unlabelled)),tmp)
            tmp.replace(path)
            print("encoder",regime,fold,flush=True)


if __name__=="__main__":pretrain()
