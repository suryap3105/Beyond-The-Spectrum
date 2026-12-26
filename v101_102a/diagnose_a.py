"""Post-design attribution of lost detections and restrained score averaging. This does not select a model."""
from assess_a import *
def run():
    W.init();check('forecast')
    t=K.y;pred={};rows=[];refits=[];closed={};test_groups=K.group_masks()
    for k in range(30):
        s=K.roles(k);ix=s['test'];a=U.read(F/f'v{k:02}.npz')
        raw=dict(zip(a['keys'],a['raw']));out=dict(zip(a['keys'],a['values']));par=dict(zip(a['keys'],a['params']))
        for name in POL:
            stem=name+'__';base=stem+'baseline'
            cases={arm:raw[stem+arm] for arm in ARMS}
            cases['half']=.5*(cases['baseline']+cases['both'])
            if k<5:
                cases['recalibrated_full']=raw[stem+'fixed_full']
                cases['half_full']=.5*(cases['recalibrated_full']+cases['both'])
            for key,value in cases.items():
                current,cf,rule=W.score(value,s)
                if key in ARMS:np.testing.assert_allclose(current,out[stem+key],atol=1e-9,rtol=0)
                if k<5:
                    k0=stem+key;pred.setdefault(k0,np.full((N,4),np.nan))[ix]=current
                    closed.setdefault(k0,np.zeros(N,bool))[ix]=rule['cut']>1
                    rows.append(dict(key=k0,fold=k,cutoff=rule['cut'],reason=rule['reason'],max_recall=rule['max_recall_in_budget'],
                        best_precision=rule['best_precision_in_budget'],n_Ibc=rule['positives']))
                elif key=='half':
                    j=~K.q[ix];m=U.metric(t[ix][j],current[j]);orig=U.metric(t[ix][j],out[base][j])
                    refits.append(dict(rep=k-5,key=stem+key,**{f:m[f]-orig[f] for f in ['AP','low','recall','FPR','loss','balanced','ECE']}))
    outputs(rows,'followup_cuts');outputs(refits,'followup_refits')
    U.write(R/'followup.npz',ids=K.ids[:N],**pred)
    summary=[];paired=[]
    for name,grp in [('sparse',~K.q),('combined',np.ones(N,bool))]:
        for key,v in pred.items():
            p=v[grp,2];y=t[grp];base=pred[key.split('__')[0]+'__baseline'][grp,3]==2
            d=v[grp,3]==2;z=closed[key][grp]
            cap=int(.02*sum(y!=2))
            boundary=np.sort(p[y!=2])[::-1][cap]
            ranked=(p>boundary)&(y==2)
            m=detail(y,v[grp])
            assert sum(ranked)==m['tp_at_2']
            summary.append(dict(key=key,group=name,**m,ibc_closed=sum(z&(y==2)),top_closed=sum(z&ranked),
                top_not_called_open=sum(~z&ranked&~d),top_called=sum(d&ranked),
                old_true_lost_closed=sum(z&base&(y==2)),old_true_lost_open=sum(~z&base&~d&(y==2)),gained=sum(~base&d&(y==2))))
        for h in POL:
            keys=[h+'__'+k for k in ['baseline','recalibrated_full','half','half_full']]
            paired+=U.H.draws(t,pred,grp,name,keys,False)
    outputs(summary,'followup');outputs(paired,'followup_paired')
    print(pd.DataFrame(summary).query("group=='sparse'")[['key','TP','FP','AP','low','top_closed','top_not_called_open','gates']].round(4).to_string(index=False))
if __name__=='__main__':run()
