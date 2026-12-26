"""Compare constrained decisions without using held labels to fit the gates."""
from precision_model import *
from sklearn.model_selection import StratifiedKFold
from pivot_model import gbm,probs

def mixdata(tag='base',refined=False):
    p,x,t,s,h=datasets(tag,refined)
    a=vector(x,t,s,h,'fixed','joint')
    b=vector(x,t,s,h,'free','small')
    return p,pd.concat([a,b.add_prefix('observer_')],axis=1)

class Heads:
    def fit(self,x,l,weight):
        self.cols=sorted(x.columns[x.notna().any()])
        a=x[self.cols].values
        self.pairs=[]
        y=l.family.map(CL.index).values
        self.prior=np.bincount(y,weights=weight)/sum(weight)
        self.flat=gbm(19).fit(a,y,sample_weight=weight)
        for j in [0,1]:
            ix=y!=1-j
            self.pairs.append(gbm(41).fit(a[ix],(y[ix]==2).astype(int),sample_weight=weight[ix]))
        return self
    def predict(self,x):
        a=x.reindex(columns=self.cols).values
        p=probs(self.flat,a)
        odds=[np.exp(-np.clip(h.booster_.predict(a,raw_score=True,num_threads=1),-25,25)) for h in self.pairs]
        q=np.column_stack([*odds,np.ones(len(p))])
        return (p+q/q.sum(1,keepdims=True))/2

def gate_threshold(y,s):
    # Preserve every positive in the cross-fitted development sample.
    return np.min(s[y==2])

def train_oof(tr,x,extra,b,queue_size):
    u=tr.family.map(CL.index).values
    prior=np.bincount(u)/len(u)
    splits=list(StratifiedKFold(5,shuffle=True,random_state=102).split(x,u))
    out=np.zeros((len(tr),3))
    def fit(ix):
        xt=pd.concat([x.iloc[ix],b])
        lt=pd.concat([tr.iloc[ix],extra])
        # Correct expanded sample back toward original training prevalence.
        c=lt.family.map(CL.index).values
        weight=prior[c]/(np.bincount(c)[c]/len(c))
        return Heads().fit(xt,lt,weight)
    for i,j in splits:
        out[j]=fit(i).predict(x.iloc[j])
    y=tr.y.to_numpy()
    s=cost_ratio(out,prior)
    # Project the unlabelled batch size using the earlier prevalence only.
    expected_negatives=queue_size*(1-prior[2])
    def cap(n):
        limit=int(np.floor(n*(1-y).sum()/expected_negatives))
        return np.sort(s[y==0])[::-1][limit]
    # At least 60 percent training recall, fixed before scoring the later data.
    cut=np.sort(s[y==1])[::-1][int(np.ceil(.60*y.sum()))-1]
    cfg=dict(floor=gate_threshold(u,s),recall60=cut,low_fp=cap(20),mid_fp=cap(49))
    model=fit(np.arange(len(x)))
    assert np.allclose(model.prior,prior)
    return model,cfg,out


def screen(refined=False):
    tag='late' if refined else 'screen'
    p,x=mixdata(refined=refined)
    extra,b=mixdata('extra',refined)
    tr=p.query("status=='train'")
    d=baseline()
    assert not set(extra.parent)&set(p.index)
    assert (tr.start+90).max()<p.loc[d.index].start.min()
    model,cfg,oof=train_oof(tr,x.loc[tr.index],extra,b,len(d))
    joblib.dump((model,cfg),DEST/(tag+'.joblib'))
    pd.DataFrame(oof,index=tr.index,columns=CL).to_csv(DEST/(tag+'_oof.csv'))
    q=model.predict(x.loc[d.index])
    s=cost_ratio(q,model.prior)
    f=pd.DataFrame(q,index=d.index,columns=CL)
    f['ratio']=s
    rows=[]
    for name,k in [('cost',s>1),('recall60',s>=cfg['recall60']),('low_fp',s>cfg['low_fp']),('mid_fp',s>cfg['mid_fp']),
                   ('veto_only',d.old_cut&(s>=cfg['floor'])),('mixed',d.old_cut&(s>=cfg['floor'])|(s>cfg['low_fp']))]:
        rows.append(dict(arm=name,**decision(d,k)))
        f[name]=k
    print('OOF rule',cfg,flush=True)
    print('Later',metric(d,q[:,2],tag),flush=True)
    print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)
    f.to_csv(DEST/(tag+'.csv'))
    pd.DataFrame(rows).to_csv(DEST/(tag+'_decisions.csv'),index=False)


if __name__=='__main__':
    import sys,precision_screen
    with threadpool_limits(limits=1):
        precision_screen.screen('--refine' in sys.argv)
