"""Parallel TimeModAttn reproduction and an error-aware sparse variant."""
from data import *
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.mha.set_fastpath_enabled(False)

class TimeFiLM(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.affine=nn.Linear(24,2*k,bias=False)
        self.register_buffer('freq',2*np.pi*torch.arange(1,13)/135.)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.affine.weight)
            self.affine.weight.mul_(torch.exp(-.5*torch.arange(12)).repeat(2))
        self.mix=nn.Sequential(nn.Linear(k,k),nn.ReLU())
    def forward(self,x,t):
        if self.training:t=t+.5*(torch.rand_like(t)-.5)
        a=t.unsqueeze(-1)*self.freq
        scale,bias=self.affine(torch.cat((a.sin(),a.cos()),dim=-1)).chunk(2,dim=-1)
        return self.mix(x*torch.tanh(scale)+bias)

class Stream(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.proj=nn.Linear(6 if variant else 1,64,bias=False)
        self.film=TimeFiLM(64)
        self.att=nn.TransformerEncoderLayer(64,4,dim_feedforward=128,dropout=.1,batch_first=True)
    def forward(self,z,valid):
        # Nonexistent band has a dummy token to avoid all-masked softmax. Its output is zero.
        n=valid.sum(1)
        t=z[:,:,0]
        inputs=z[:,:,1:7] if self.variant else z[:,:,1:2]
        x=self.film(self.proj(inputs),t)
        padding=~valid
        padding[:,0]=False
        causal=torch.ones(t.shape[1],t.shape[1],dtype=torch.bool).triu(1)
        a=self.att(x,src_mask=causal,src_key_padding_mask=padding,is_causal=True)
        return a[torch.arange(len(a)),(n-1).clamp(min=0)]*(n>0).float().unsqueeze(-1)

class TimeModAttn(nn.Module):
    def __init__(self,variant=False):
        super().__init__()
        self.variant=variant
        self.stream=nn.ModuleList([Stream(variant) for _ in range(2)])
        self.join=nn.Sequential(nn.Linear(128,128,bias=False),nn.BatchNorm1d(128))
        self.head=nn.Sequential(nn.Linear(128,128),nn.ReLU(),nn.Dropout(.5),
                         nn.Linear(128,64),nn.ReLU(),nn.Dropout(.5),nn.Linear(64,5 if variant else 3))
        self.gru=nn.ModuleList([nn.GRU(1,128,batch_first=True) for _ in range(2)])
        self.readout=nn.ModuleList([nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)) for _ in range(2)])
    def encode(self,batch):
        return self.join(torch.cat([stream(*item) for stream,item in zip(self.stream,batch)],dim=1))
    def forward(self,batch,reconstruct=False):
        a=self.encode(batch)
        logits=self.head(a)
        if not reconstruct:return logits
        loss=0.
        for i,(x,mask) in enumerate(batch):
            t=x[:,:,0]
            dt=torch.diff(t,dim=1,prepend=torch.zeros_like(t[:,:1]))
            h,_=self.gru[i](torch.log1p(dt.clamp(min=0)).unsqueeze(-1),a.unsqueeze(0).contiguous())
            pred=self.readout[i](h).squeeze(-1)
            loss=loss+((((pred-x[:,:,7])**2)*mask).sum(1)/mask.sum(1).clamp(min=1)).mean()/2
        return logits,loss

def raw(v,r):
    a=v.copy()
    a[:,0]-=a[0,0]
    a[:,2:]*=10**(.4*(23.90006562228-r.zp+np.array([r.ext0,r.ext1])[a[:,1].astype(int),None]))
    return a
def inputs(a,atlas,mu,sd):
    out=[]
    peak=max(a[:,2].max(),1e-6)
    for b in (0,1):
        s=a[a[:,1]==b]
        t,_,f,e=s.T
        log=np.log(f+1e-6)
        out.append(np.column_stack((t,(log-mu[b])/sd[b],np.log(f/peak+1e-5),
                      np.log1p(f/e)/4,np.log1p(np.diff(t,prepend=0))/3,
                      np.log1p(np.arange(1,len(t)+1))/4,np.full(len(t),int(atlas)),f/1000)).astype('f4'))
    return out
def collate(items):
    out=[]
    for b in range(2):
        n=np.array([len(item[b]) for item in items])
        L=max(1,n.max())
        x=np.zeros((len(n),L,8),dtype='f4')
        for i,a in enumerate(items):x[i,:n[i]]=a[b]
        out.append((torch.from_numpy(x),torch.from_numpy(np.arange(L)[None,:]<n[:,None])))
    return out

def train(meta,vis,synth,y,variant):
    seed=SEED+int(variant)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=TimeModAttn(variant)
    z=np.array([group(x) for x in y])
    if not variant:z=np.select([z==1,(z==0)|(z==3)],[1,0],default=2)
    sample=[np.flatnonzero(z==i) for i in range(5 if variant else 3)]
    assert all(map(len,sample))
    empirical=[];sim=[];atlas=[]
    for k in y.index:
        r=meta.loc[k]
        empirical.append(raw(vis[k],r))
        sim.append([raw(v,r) for v in synth[k]])
        atlas.append(r.survey=='ATLAS')
    merged=np.vstack([x for seq in sim for x in seq])
    log=[np.log(merged[merged[:,1]==b,2]+1e-6) for b in (0,1)]
    mu=[float(v.mean()) for v in log]
    sd=[float(v.std()) for v in log]
    def batch(ids,pre):
        items=[]
        for i in ids:
            a=sim[i][rng.integers(8)] if pre else empirical[i]
            day=rng.choice(DAYS,p=[.12,.13,.2,.15,.4])
            a=a[a[:,0]<=day].copy()
            p=rng.choice([0.,.1,.5],p=[.25,.4,.35]) if variant else .1
            mask=rng.random(len(a))>=p
            if variant and rng.random()<.3:
                left=rng.uniform(1,25)
                mask&=(a[:,0]<left)|(a[:,0]>left+10)
            mask[0]=True
            a=a[mask]
            a[:,2]=np.maximum(a[:,3],a[:,2]+.3*a[:,3]*rng.normal(size=len(a)))
            items.append(inputs(a,atlas[i],mu,sd))
        return collate(items),torch.tensor(z[ids],dtype=torch.long)
    logs=[]
    for stage in ['synthetic','empirical']:
        pre=stage=='synthetic'
        if pre:
            opt=torch.optim.Adam(model.parameters(),lr=.0011,weight_decay=.0002)
            epochs,bs=14,200
        elif variant:
            opt=torch.optim.AdamW([{'params':model.stream.parameters(),'lr':.00035},
                  {'params':model.join.parameters(),'lr':.00035},{'params':model.head.parameters(),'lr':.001}],weight_decay=.0002)
            epochs,bs=18,64
        else:
            opt=torch.optim.SGD(model.head.parameters(),lr=.001,momentum=.9)
            epochs,bs=24,50
            for p in model.parameters():p.requires_grad_(False)
            for p in model.head.parameters():p.requires_grad_(True)
        for ep in range(epochs):
            if pre:opt.param_groups[0]['lr']=.0011*min(1.,(ep+1)/10)
            model.train(pre or variant)
            model.head.train()
            total=[]
            order=np.concatenate([rng.choice(ids,int(np.ceil(len(y)/len(sample)))) for ids in sample])
            rng.shuffle(order)
            for ix in range(0,len(order),bs):
                ids=order[ix:ix+bs]
                if len(ids)<2:continue
                q,label=batch(ids,pre)
                opt.zero_grad(set_to_none=True)
                if pre:
                    logits,mse=model(q,True)
                    loss=1e4*mse+F.cross_entropy(logits,label)
                else:loss=F.cross_entropy(model(q),label)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
                total.append(float(loss.detach()))
            logs.append([stage,ep+1,float(np.mean(total))])
            if ep in (0,epochs-1):print('sparse' if variant else 'baseline',*logs[-1],flush=True)
    return dict(model=model.cpu().state_dict(),mu=mu,sd=sd,variant=variant,loss=logs)

def predict(state,m,c):
    model=TimeModAttn(state['variant'])
    model.load_state_dict(state['model'])
    model.eval()
    rows=[]
    with torch.inference_mode():
        for h in DAYS:
            items=[]
            for k,r in m.iterrows():
                a=raw(prefix(c[k],h),r)
                items.append(inputs(a,r.survey=='ATLAS',state['mu'],state['sd']))
            # Length buckets reduce computation. Original order is restored.
            order=np.argsort([max(map(len,x)) for x in items])
            n=5 if state['variant'] else 3
            result=np.zeros((len(m),n))
            for i in range(0,len(order),128):
                ids=order[i:i+128]
                q=collate([items[j] for j in ids])
                result[ids]=model(q).softmax(1).numpy()
            assert np.isfinite(result).all()
            a=pd.DataFrame(result,index=m.index,columns=['Ia','Ibc','IIb','pec','II'] if n==5 else ['Ia','Ibc','II'])
            a['horizon']=h
            rows.append(a)
    return pd.concat(rows).rename_axis('parent').reset_index().set_index(['parent','horizon'])

def run():
    m,c=data()
    syn=joblib.load(W/'spm.joblib')
    for tag,roles in [('inner',['fit']),('final',['fit','refit_only','inner'])]:
        y=truth(roles)
        for variant in [False,True]:
            name='sparse' if variant else 'baseline'
            path=W/f'{tag}_{name}.pt'
            if not path.exists():
                state=train(m,c,syn,y,variant)
                torch.save(state,path)
            else:state=torch.load(path,weights_only=True)
            q=m[m.role.eq('inner')] if tag=='inner' else m[m.role.isin(['calibration','outer'])]
            p=predict(state,q,c)
            p.to_parquet(W/f'{tag}_{name}.parquet')
            print(tag,name,len(y),len(q),flush=True)
if __name__=='__main__':
    if (W/'protocol.json').exists():raise RuntimeError('Training closed')
    run()

