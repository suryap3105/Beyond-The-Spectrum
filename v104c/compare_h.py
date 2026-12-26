"""Paired resampling, uncertainty-source contrasts, gate checks and transfer requirements."""
from common_h import *
from report_h import SECOND,PRIMARY
def load(name):return pd.read_csv(R/(name+'.csv'))
def run():
    init();check('risk');check('forecast')
    p=read(R/'heldout.npz')
    assert np.array_equal(p.pop('ids'),K.ids[:N])
    groups=K.group_masks();m=load('metrics').set_index(['group','key'])
    xf=load('transfer').set_index(['group','test','key'])
    rows=[]
    main=[REF,*PRIMARY,*SECOND]
    for g in ['sparse','combined','sparse_main','sparse_added','sparse_no_pair','short_paired','repeat_sparse']:
        keys=[REF]+[k for k in p if k!=REF] if g in ['sparse','combined'] else main
        rows+=H.draws(K.y,p,groups[g],g,keys,False)
        if g in ['sparse','combined']:
            for k in ['flat','peak']:
                rows+=H.draws(K.y,p,groups[g],g,[k,*PRIMARY,'cc_first','ii_first','pairwise','conditional_cross',REF],False)
            for k in ['bridge','conditional']:
                if k!=REF:rows+=H.draws(K.y,p,groups[g],g,[k,k+'_boot',k+'_flux',k+'_cross'],False)
                rows+=H.draws(K.y,p,groups[g],g,[k+'_boot',k+'_cross'],False)
                rows+=H.draws(K.y,p,groups[g],g,[k+'_flux',k+'_cross'],False)
    pairs=pd.DataFrame(rows)
    assert not pairs.duplicated(['reference','key','group','metric']).any()
    dump(pairs,'paired')
    select=[]
    for k in p:
        if k==REF:continue
        ok=dict(complete=True,absolute=True,gain=True,noninferior=True)
        for g in ['sparse','combined']:
            z=pairs[(pairs.reference==REF)&(pairs.key==k)&(pairs.group==g)].set_index('metric')
            target=m.loc[(g,k)]
            ok['complete']&=bool(target.coverage==1.)
            ok['absolute']&=bool(target.passes)
            ok['gain']&=all(z.loc[h,'delta']>=.01 and z.loc[h,'lower']>0 for h in ['AP','recall'])
            ok['noninferior']&=all(z.loc[h,'lower']>=-.01 for h in ['AP','low']) and z.loc['ECE','upper']<=.01 and all(z.loc[h,'upper']<=.025 for h in ['loss','balanced'])
        # Separately check the sign of changes across both sources, time and all spatial rotations.
        ok['sources']=all(m.loc[(g,k),f]>m.loc[(g,REF),f] for g in ['sparse_main','sparse_added'] for f in ['AP','recall'])
        ok['transfer']=all(xf.loc[('sparse',g,k),f]>xf.loc[('sparse',g,REF),f] for g in ['time','all_fields','sky_sectors'] for f in ['AP','recall'])
        select.append(dict(key=k,reference=REF,**ok,advance=all(ok.values())))
    dump(select,'selection')
    print('Gates',m.loc['sparse'].gates.max(),m.loc['combined'].gates.max(),'advanced',sum(q['advance'] for q in select))
if __name__=='__main__':run()
