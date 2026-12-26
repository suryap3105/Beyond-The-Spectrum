"""Paired parent uncertainty. Do not use controls or hypothetical matched-FPR thresholds to choose policies."""
from metrics_k import *
def run():
    C.verify(R/'special_seal.json');C.verify(R/'fixed_seal.json')
    K.init()
    with np.load(R/'heldout.npz') as b:
        assert np.array_equal(b['ids'],K.ids[:N])
        p={name:b[name] for name in b.files if name!='ids'}
    measures=pd.read_csv(R/'metrics.csv')
    rows=[];groups=K.group_masks()
    for name in VIEW:
        ref=tag(name);keys=[ref]+[k for k in p if k!=ref and k.split('__')[0]==name]
        for grp in ['sparse','combined']:
            rows+=draws(K.y,p,groups[grp],grp,keys,name=='gr_peak' and grp=='sparse')
        if name in MAIN_V:
            short=[ref,tag(name,'pool','partial'),tag(name,'pool','partial',1,1),tag(name,'blend','partial',1,1)]
            for g in ['sparse_main','sparse_added','unpaired','short_paired','repeat_sparse']:
                rows+=draws(K.y,p,groups[g],g,short,False)
        print('Paired',name,flush=True)
    for grp in ['sparse','combined']:
        rows+=draws(K.y,p,groups[grp],grp,[tag('observer'),BASE,FIXED,FULL,tag('pair_corrected'),tag('pair_corrected','pool','partial')],False)
    t=pd.DataFrame(rows)
    dump(t,'paired')
    checks=[]
    for k in p:
        ref=tag(k.split('__')[0])
        if ref==k:continue
        m=measures[measures.key==k].set_index('group')
        a=t[(t.reference==ref)&(t.key==k)].set_index(['group','metric'])
        ok=dict(complete=True,absolute=True,paired_gain=True,noninferior=True)
        for name in ['sparse','combined']:
            s=a.loc[name]
            ok['complete']&=m.loc[name,'coverage']==1
            ok['absolute']&=bool(m.loc[name,'passes'])
            ok['paired_gain']&=all(s.loc[g,'delta']>=.01 and s.loc[g,'lower']>0 for g in ['recall','AP'])
            ok['noninferior']&=all(s.loc[g,'lower']>=-.01 for g in ['AP','low']) and s.loc['ECE','upper']<=.01 and all(s.loc[g,'upper']<=.025 for g in ['loss','balanced'])
        checks.append(dict(key=k,reference=ref,**ok,advance=all(ok.values())))
    dump(pd.DataFrame(checks),'selection')
    print('Advanced',sum(v['advance'] for v in checks))
if __name__=='__main__':run()
