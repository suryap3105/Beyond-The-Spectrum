"""Exploratory follow-up. Preserve nominal decisions. Flags for review receive no detection credit."""
from common_h import *
from risk_h import RISK,TARGETS,VARY
def run():
    init();check('risk');check('forecast')
    p=read(R/'heldout.npz');r=read(R/'risk.npz')
    assert np.array_equal(p['ids'],r['ids']) and np.array_equal(p['ids'],K.ids[:N])
    assert RISK==list(r['methods']) and np.array_equal(TARGETS,r['targets'])
    # All routes and budgets are computed without using target labels.
    routes={};dec={}
    for h in VARY:
        v=p[h];calls=v[:,3]==2
        uncertain=r[h+'_set'][1,:,2]
        for idx,k in enumerate(TARGETS[:-1]):
            for kind in ['by_cell','combined','entropy','model','flux']:
                flag=~r[h+'_accept'][RISK.index(kind),idx]
                routes[h,kind,k]=flag&~calls
                if kind=='by_cell':routes[h,'by_cell_and_set',k]=flag&uncertain&~calls
        routes[h,'set_includes_ibc',0]=uncertain&~calls
        # Equal-volume per-rotation score review comparator. Compare the same number of uncalled parents in each coverage cell.
    for (name,rule,k),flag in list(routes.items()):
        old=p[name];candidate=old[:,3]!=2
        use=np.zeros(N,bool)
        for i in range(5):
            for g in range(4):
                x=(K.h.fold.values==i)&(K.cell[:N]==g)
                for quality in [False,True]:
                    w=x&(K.q==quality);n=sum(w&flag)
                    ids=np.flatnonzero(w&candidate)
                    take=ids[np.argsort(-old[ids,2],kind='stable')[:n]]
                    use[take]=True
        assert use.sum()==flag.sum() and not (use&~candidate).any()
        dec[name,rule,k]=use
    historical=read(A/'heldout.npz');assert np.array_equal(historical.pop('ids'),K.ids[:N])
    never=~np.any([v[:,3]==2 for v in historical.values()],axis=0)
    ia=p[REF][:,3]==0
    total=[];sets=[];arr={}
    for (h,rule,k),flag in routes.items():
        alt=dec[h,rule,k]
        arr[f'{h}__{rule}__{int(100*k)}']=np.column_stack([flag,alt])
        calls=p[h][:,3]==2
        assert not (calls&flag).any()
        for group,j in K.group_masks().items():
            if group not in ['sparse','combined','sparse_no_pair','short_paired','repeat_sparse','sparse_main','sparse_added']:continue
            t=(K.y==2)&j
            total.append(dict(key=h,method=rule,target=k,group=group,n=sum(j),Ibc=sum(t),
                TP=sum(t&calls),FP=sum(j&calls&~t),flagged=sum(j&flag),flagged_ibc=sum(t&flag),prior_57=sum(t&flag&never),
                conditional_Ia=sum(t&flag&ia),score_flagged=sum(j&alt),score_ibc=sum(t&alt),score_57=sum(t&alt&never),
                score_conditional_Ia=sum(t&alt&ia)))
    for h in VARY:
        for i,label in enumerate(['class','class_coverage']):
            a=r[h+'_set'][i]
            for group,j in K.group_masks().items():
                t=(K.y==2)&j;single=(a.sum(1)==1)&a[:,2]
                sets.append(dict(key=h,method=label,group=group,n=sum(j),Ibc=sum(t),set_includes_Ibc=sum(j&a[:,2]),
                       includes_true=sum(t&a[:,2]),singletonTP=sum(t&single),singletonFP=sum(j&~t&single),
                       only_Ibc_precision=sum(t&single)/sum(j&single) if sum(j&single) else np.nan))
    dump(total,'review_flags');dump(sets,'set_counts')
    write(R/'review_flags.npz',ids=K.ids[:N],**arr)
    print('Checked',len(routes),'review routes without changing a decision')
if __name__=='__main__':run()
