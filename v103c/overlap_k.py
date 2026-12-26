"""Exploratory error overlap and optimistic limits. Labels used here may never set a deployed rule."""
from calibrate_k import *
COND=tag('pair_corrected')
def frontier(y,p,mask,names):
    # Minimal false calls to reach each number of hits with one score and one tied cutoff.
    n=int(sum(y[mask]==2))
    best=np.full(n+1,len(y)+1,int);best[0]=0
    for name in names:
        s=p[name][mask,2];ix=np.argsort(-s,kind='stable')
        end=np.r_[np.diff(s[ix])!=0,True];t=y[mask][ix]==2
        np.minimum.at(best,np.cumsum(t)[end],np.cumsum(~t)[end])
    return np.minimum.accumulate(best[::-1])[::-1]
def optimistic(y,p,j,names,cells):
    total=np.zeros_like(j);best=np.array([0])
    for g in cells:
        mask=g&j
        assert not np.any(total&mask)
        total=total|mask
        a=frontier(y,p,mask,names)
        # Allocate the global FP budget to the cells in every possible way.
        result=np.full(len(best)+len(a)-1,len(y)+1,int)
        for i,v in enumerate(best):result[i:i+len(a)]=np.minimum(result[i:i+len(a)],v+a)
        best=result
    assert np.array_equal(j,total) and (np.diff(best)>=0).all()
    tr=sum(y[j]==2);neg=sum(y[j]!=2)
    assert len(best)==tr+1 and best[-1]<=neg
    t=np.arange(tr+1);r=t/tr;f=best/neg
    precision=.083*r/(.083*r+.917*f+1.e-20)
    return dict(Ibc=tr,others=neg,min_FP_60=best[int(np.ceil(.6*tr))],
                min_FPR_60=best[int(np.ceil(.6*tr))]/neg,best_precision_60=precision[r>=.6].max(),
                TP_at_2=t[f<=.02].max(),TP_at_4=t[f<=.04].max(),TP_both=t[(f<=.04)&(precision>=.70)].max(initial=0))
def compute(p):
    g=K.group_masks();j=g['sparse'];y=K.y
    three=[BASE,tag('observer'),COND];allkeys=list(p)
    rows=[];front=[]
    for label,names in [('peak',[BASE]),('partial',[FIXED]),('conditional',[COND]),('original_three',three),
                        ('all_peak',[k for k in allkeys if k.startswith('gr_peak__')]),('all_146',allkeys)]:
        calls=np.column_stack([p[name][:,3]==2 for name in names])
        for group in ['sparse','sparse_no_pair','short_paired','repeat_sparse','sparse_main','sparse_added','sparse_missing']:
            x=g[group];t=(y==2)&x;any_call=calls.any(1)
            rows.append(dict(set=label,group=group,Ibc=sum(t),any_TP=sum(any_call&t),any_FP=sum(any_call&x&~t),
                 all_missed=sum(t&~any_call),recovered_conditional_Ia=sum(any_call&t&(p[COND][:,3]==0)),
                 missed_conditional_Ia=sum(~any_call&t&(p[COND][:,3]==0)),shared_with_conditional=sum(any_call&t&(p[COND][:,3]==2))))
        for way,cells in [('single',[j]),('by_cell',[K.cell[:N]==k for k in range(3)])]:
            front.append(dict(set=label,cutoff=way,**optimistic(y,p,j,names,cells)))
    return pd.DataFrame(rows),pd.DataFrame(front)
def run(save):
    K.init();C.verify(R/'fixed_seal.json');C.verify(R/'special_seal.json')
    with np.load(R/'heldout.npz') as f:
        assert np.array_equal(f['ids'],K.ids[:N])
        p={k:f[k] for k in f.files if k!='ids'}
    a,b=compute(p)
    ref=pd.read_csv(R/'metrics.csv').query("group=='sparse'")
    s=b.query("set=='all_146' and cutoff=='single'").iloc[0]
    assert np.isclose(s.min_FPR_60,ref.min_fpr_60.min()) and s.TP_at_2==ref.tp_at_2.max() and s.TP_at_4==ref.tp_at_4.max()
    for key,t in [('overlap',a),('optimistic',b)]:
        if save:dump(t,key)
        else:
            saved=pd.read_csv(R/(key+'.csv'),float_precision='round_trip')
            # CSV stores counts without platform-width metadata. Compare every value exactly.
            pd.testing.assert_frame_equal(t,saved,check_dtype=False,check_exact=True)
    if save:
        print(a[(a.group=='sparse')|(a.set=='all_146')].to_string(index=False))
        print(b.round(4).to_string(index=False))
    else:print('Verified overlap and per-cell score limits')
if __name__=='__main__':run(True)
