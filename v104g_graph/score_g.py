"""Operational screening, strict threshold transfer and orthogonal factorial contrasts."""
from head_g import *
sys.path.insert(0,str(R/'v101_102d_replication'))
from common_d import U
RULES=['fixed','pooled','sparse']
def variants(k,f,n,idx,m):
    a=np.load(D/f'edges{k}.npz');u=np.load(D/f'learn{k}.npz')
    assert np.array_equal(idx,a['idx']) and np.array_equal(idx,u['idx'])
    y={'frozen':f}
    sc=a['scores'][m:];es=a['ess'][m:]
    for j,key in enumerate(TRIALS):
        y[key]=blend(f,sc[:,j//2],es[:,j//2],u['prior'],n,bool(j%2))
    for name,score,eff in [('permuted',a['sham'][m:],a['sham_ess'][m:]),('sharp',u['sharp_z'][m:],u['sharp_eff'][m:])]:
        y[name]=blend(f,score,eff,u['prior'],n)
    v=graph_prob(sc[:,-1],u['prior'])
    y['graph_only']=v
    y['replace_II_Ibc']=update(f,v,np.ones(len(f)))
    y['flat_half']=update(f,v,np.full(len(f),.5))
    y['strong_color_only']=blend(f,sc[:,63],es[:,63],u['prior'],n,False)
    assert np.allclose(y.pop('strong_color_only'),y['b1111110'])
    prev=np.load(F/f'graph{k}.npz')
    assert np.array_equal(idx,prev['idx'])
    y['prior_graph']=prev[GF.MAIN][m:]
    y['prior_pair']=update(f,y['prior_graph'],np.ones(len(f)))
    for name in u.files:
        if name in ['idx','sharp_z','sharp_eff','prior']:continue
        y[name]=u[name][m:]
    y['proto_pair']=update(f,y['proto1'],np.ones(len(f)))
    y['self_pair']=update(f,y['self1'],np.ones(len(f)))
    return y
def run():
    check()
    h,Y,sp,ref=load();si=np.flatnonzero(sp);qs=np.load(D/'queries.npz');ok=qs['ok']
    rules={r:{} for r in RULES};trace=[];raw=[]
    known=np.load(F/'cut_inputs.npz')
    for k in range(5):
        t,ca,th,te=local_roles(h,sp,ok,k);idx=np.r_[ca,th,te]
        pin=si[th];ix=si[te]
        dense=known['dense'+str(k)];dt=known['id'+str(k)]
        dte=np.flatnonzero((h.fold.values==k)&~sp)
        old=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz')
        orig=float(old['cutoffs'][old['keys'].tolist().index('conditional')])
        o=np.argsort(known['sid'+str(k)])
        assert np.array_equal(pin,known['sid'+str(k)][o])
        f=np.vstack([known['sparse'+str(k)][o],ref[ix,:3]])
        vals=variants(k,f,qs['count'][np.r_[th,te]],idx,len(ca))
        for key,values in vals.items():
            assert np.isfinite(values).all() and np.allclose(values.sum(1),1.) and values.min()>=0
            s=values[:len(th),2];p=values[len(th):]
            for rule in RULES:
                if key not in rules[rule]:rules[rule][key]=ref.copy()
                w=rules[rule][key]
                if rule=='fixed':
                    b=orig;why='frozen_cutoff'
                else:
                    tr_y=Y[pin] if rule=='sparse' else Y[np.r_[pin,dt]]
                    tr_s=s if rule=='sparse' else np.r_[s,dense[:,2]]
                    met=U.Z.operating(tr_y,tr_s);b=met['cut'];why=met['reason']
                    assert b==cutoff(tr_y,tr_s) and U.Z.feasible(tr_y,tr_s>=b)
                    if rule=='pooled':w[dte]=decide(ref[dte,:3],b)
                w[ix]=decide(p,b)
                trace.append(dict(rule=rule,key=key,fold=k,cut=b,closed=b>1,reason=why))
        print('Closures and predictions',k,flush=True)
    np.testing.assert_allclose(rules['fixed']['frozen'],ref,equal_nan=True)
    prev=np.load(F/'pooled_oof.npz')
    for name,paired in [('frozen','recut'),('prior_graph',GF.MAIN),('prior_pair','retain_Ia_net'),('self1','self1111')]:
        np.testing.assert_allclose(rules['pooled'][name],prev[paired],equal_nan=True,atol=1e-9)
    trace=table(trace,'thresholds')
    cl=trace.groupby(['rule','key']).closed.sum()
    gates=[];rows=[]
    for rule,arms in rules.items():
        np.savez_compressed(D/(rule+'.npz'),ids=h.index.to_numpy(str),**arms)
        for key,w in arms.items():
            assert np.array_equal(w[:,3]>=0,ref[:,3]>=0)
            for label,use in [('sparse',sp),('combined',np.ones(len(Y),bool))]:
                good=use&(w[:,3]>=0);p=w[good,:3];y=Y[good];t=y==2
                met=U.metric(Y[use],w[use])
                base=dict(rule=rule,key=key,group=label)
                tests=U.evaluate(met)
                gates.append(dict(**base,**tests,support=met['coverage']==1,passed=met['passes']))
                for j,c in enumerate(B.cls):
                    a=(y==j)
                    met['recall_'+c]=sum(use&(Y==j)&(w[:,3]==j))/sum(use&(Y==j))
                    met['loss_'+c]=-np.log(p[a,j].clip(1e-12)).mean()
                    if j<2:
                        m=t|a;z=p[m,2]/(p[m,2]+p[m,j]).clip(1e-12)
                        met['auc_vs_'+c]=auc(t[m],z);met['low_vs_'+c]=low(t[m],z)
                rows.append(dict(**base,closed=cl.loc[rule,key],**met))
        print('Metrics',rule,flush=True)
    t=table(rows,'metrics');table(gates,'gates')
    effects=[]
    for (rule,group),r in t.groupby(['rule','group']):
        frame=r.set_index('key').loc[TRIALS]
        signs=2*np.array([list(map(int,k[1:])) for k in TRIALS])-1
        cols=['AP','low','macro_F1','recall','FPR','loss','balanced','ECE','loss_Ibc','recall_II','auc_vs_Ia','auc_vs_II','closed']
        for depth in range(1,8):
            for j in itertools.combinations(range(7),depth):
                s=np.prod(signs[:,j],axis=1)
                values=(s@frame[cols].values)*(2**depth/len(frame))
                effects.append(dict(rule=rule,group=group,degree=depth,term=' x '.join(TAGS[i] for i in j),**dict(zip(cols,values))))
    table(effects,'factorial')
    print(t.query("group=='sparse' and rule=='fixed' and key in ['frozen','self1','proto1','b1111111','prior_graph','permuted','sharp','graph_only','replace_II_Ibc']").loc[:,['key','TP','FP','AP','low','macro_F1','balanced','loss_Ibc','gates']].round(4).to_string(index=False))
    print(len(t),t.passes.sum())
if __name__=='__main__':run()
