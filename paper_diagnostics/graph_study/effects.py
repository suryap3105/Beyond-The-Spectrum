"""Paired differences with fixed predictions and exact reconstruction of screening metrics."""
from common import *
from paired import distributions
from scipy.stats import binomtest
links=[('frozen','ETgate_II'),('frozen','ETpair_II'),('frozen','ETpair_Ia'),('frozen','ETgate_Ia'),('frozen','avg_probs'),('ET_flat','ETgate_II'),('frozen','ET_flat'),('ET_flat','ET_hier'),('ET_flat','ET_flat_weighted_temp'),('LGB_flat','ET_flat'),
 ('ET_flat','drop_all_color'),('ET_flat','drop_measured_color'),('ET_flat','drop_fit_color'),('ET_flat','drop_support_uncertainty'),
 ('ET_flat','color_only'),('ET_flat','ET_plus_dual'),('frozen','ET_plus_dual'),
 ('self_independent','all_independent'),('self_independent','dual_independent'),
 ('all_joint','all_independent'),('set','mean'),('set','typed'),('no_edges_sum','sum'),
 ('self_independent','specialists'),('dual_independent','specialists'),('tree_self','tree_specialists'),
 ('clipped','dual8'),('copy','dual8'),('random_pair','dual8'),('clipped','color8'),('clipped','shape8')]
def run():
    h,y,x,q,s=data();scores={};decs={};samples=[];summary=[];parts=[]
    tags=['comparison','neighbors','visits','routed','leaf_size','sensitivity','swap']
    for tag in tags:
        if not (G/(tag+'.csv')).is_file():continue
        a=np.load(G/(tag+'.npz'));d=np.load(G/(tag+'_decisions.npz'));f=pd.read_csv(G/(tag+'.csv')).set_index('model')
        assert np.array_equal(a['ids'],h.index) and np.array_equal(a['y'],y)
        for name in f.index:
            p=a[name];w=d[name];assert name not in scores
            scores[name]=p;decs[name]=w
            if name not in set(sum(links,()))|{'leaf1','leaf15','ET_ovr','dual4','dual16','topology','reversed'}:continue
            assert np.isclose(f.at[name,'AP'],ap(y==2,p[:,2]))
            assert np.isclose(f.at[name,'low'],low(y==2,p[:,2]))
            assert f.at[name,'transfer_TP']==sum(w&(y==2))
            for k,tr,ca,th,te in rotations(h):
                v=p[te];t=y[te]==2
                samples.append(dict(model=name,fold=k,AP=ap(t,v[:,2]),low=low(t,v[:,2]),positives=t.sum(),TP=sum(w[te]&t),FP=sum(w[te]&~t)))
            t=y==2;arg=p.argmax(1);tp=sum(t&w);fp=sum(~t&w)
            for i,c in enumerate(cls):
                sel=y==i
                summary.append(dict(model=name,truth=c,n=sum(sel),top_Ia=sum(sel&(arg==0)),top_II=sum(sel&(arg==1)),top_Ibc=sum(sel&(arg==2)),called_Ibc=sum(w&sel),
                    mean_Ibc=p[sel,2].mean(),avglog=-np.mean(np.log(p[sel,i].clip(1e-12))),median_p=np.median(p[sel,i])))
            for group,level in [('source',h.source),('color',np.where(s['repeat'],'repeat',np.where(s.paired,'single','none'))),('subtype',h.subtype)]:
                for label in np.unique(level):
                    sel=np.array(level==label);n=sum(sel);pos=sum(t&sel)
                    if group=='subtype' and pos==0:continue
                    parts.append(dict(model=name,group=group,level=label,n=n,positive=pos,transferTP=sum(w&sel&t),transferFP=sum(w&sel&~t),
                             AP=ap(t[sel],p[sel,2]) if 0<pos<n else np.nan))
    table(summary,'by_class');table(parts,'slices');table(samples,'folds')
    pairs=[(a,b) for a,b in links if a in scores and b in scores]
    v={k:scores[k] for k in sorted(set(sum(pairs,())))}
    print('paired bootstrap',len(v),flush=True);boot=distributions(y,v)
    values=[];conds=[]
    for a,b in pairs:
        z=boot[b]-boot[a]
        for i,measure in enumerate(['AP','low','loss']):
            lo,hi=np.quantile(z[1:,i],[.025,.975])
            values.append(dict(reference=a,model=b,metric=measure,delta=z[0,i],lo=lo,hi=hi))
        for flag in [True,False]:
            sel=(y==2)==flag;left=decs[a][sel];right=decs[b][sel]
            gain=int(sum(~left&right));lost=int(sum(left&~right))
            conds.append(dict(reference=a,model=b,Ibc=flag,new_calls=gain,lost_calls=lost,shared=sum(left&right),
                              p=binomtest(gain,gain+lost).pvalue if gain+lost else 1))
    f=table(values,'contrasts');table(conds,'discordant_calls')
    print(f.query("metric=='AP'").round(4).to_string(index=False),flush=True)
if __name__=='__main__':run()
