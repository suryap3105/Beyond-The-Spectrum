"""Final retention, matched-year policy comparisons and individual error changes."""
from precision_fusion import *
from precision_inference import confirm_scores

def summarize():
    d,p,prior,risk=load_data()
    views=read('pair_all',d)
    f=read('decisions_by_parent',d)
    b=pd.read_parquet(DEST/'confirm.parquet').loc[d.index]
    old=f.pool_mild_sparse_old
    support=np.median([cost_ratio(p[k],prior) for k in ['screen','late','full','small','joint']],axis=0)
    x=confirm_scores(old,support,prob(d,'blind'),prob(views,'free'),prob(views,'fixed'),prior,d.n)
    expected=b[['current_mild_majority__three3','current_mild_majority__photo5']].min(axis=1)
    np.testing.assert_allclose(x,expected)
    keep=pd.Series(x>1,index=d.index)
    base=d.old_cut&f.consensus
    out=d[['year','label','family','n','has_z','old_cost','old_cut','preserve','oid','y']].copy()
    out['early_cost']=old>1
    out['new_ratio']=x
    out['new_call']=keep
    out['veto_keep']=base
    out['at36']=f.reference_at_36
    out['veto_plus_strong']=base|(x>2)
    out['veto_plus_very_strong']=base|(x>3)
    out['expanded_queue']=base|(keep&(views.free_ratio>2))
    out['cool_gain']=read('cooling_late',d).gain
    out['sparse90']=d.n.lt(14)
    out.to_csv(DEST/'final_by_parent.csv')
    out[out.at36&d.y.eq(0)].to_csv(DEST/'final_36.csv')
    out[d.old_cut&d.y.eq(0)].to_csv(DEST/'final_63.csv')
    rows=[]
    def add(name,k,g=d):
        e=decision(g,k)
        e.update(arm=name,cost55=int((g.old_cost&k)@g.y),previous67=int(((old.loc[g.index]>1)&k)@g.y))
        rows.append(e)
    add('old_cost',d.old_cost)
    add('previous',old>1)
    add('confirmed',keep)
    add('queue',d.old_cut)
    add('veto',base)
    add('expanded',out.expanded_queue)
    add('veto_plus2',base|(x>2))
    add('veto_plus3',base|(x>3))
    add('veto_plus5',base|(x>5))
    add('veto_plus_high_agreement',base|((x>1)&(support>3)))
    add('veto_plus_original_cost',base|d.old_cost)
    for i in (20,27,36,49):
        add(f'post_cap{i}',x>np.sort(x[d.y==0])[::-1][i])
    add('post_any65',x>=np.sort(x[d.y==1])[::-1][64])
    r=pd.DataFrame(rows)
    print(r[['arm','tp','fp','retained','new','lost','cost55','previous67','Ia','IIb','II_other','sparse','precision','recall','F1']].round(4).to_string(index=False))
    r.to_csv(DEST/'final_decisions.csv',index=False)
    rows=[]
    for tag,mask in [(str(y),d.year.eq(y)) for y in d.year.unique()]+[('sparse',d.n<14),('dense',d.n>=14),('known',d.has_z),('missing',~d.has_z)]:
        for name,k in [('original',d.old_cost),('previous',old>1),('confirmed',keep)]:
            add(tag+'_'+name,k[mask],d.loc[mask])
    g=pd.DataFrame(rows)
    print(g[['arm','tp','fp','IIb','sparse']].to_string(index=False))
    g.to_csv(DEST/'final_strata.csv',index=False)
    for name,flag in [('fp36',f.reference_at_36),('fp63',d.old_cut),('fp_new',~d.old_cut)]:
        a=out[flag&(d.y==0)]
        print(name,len(a),a.new_call.sum(),a.loc[a.new_call].label.value_counts().to_dict())
    print('AP',average_precision_score(d.y,x))
    # Resample changes on exactly the same parent, stratified by year and truth.
    rng=np.random.default_rng(231)
    rows=[]
    for name,ref in [('old',d.old_cost),('previous',old>1)]:
        delta=keep.astype(int)-ref.astype(int)
        for y in [0,1]:
            z=np.zeros(4000)
            for yr in sorted(d.year.unique()):
                sel=d.year.eq(yr)&d.y.eq(y)
                u,c=np.unique(delta[sel],return_counts=True)
                z+=rng.multinomial(sel.sum(),c/c.sum(),len(z))@u
            lo,hi=np.quantile(z,[.025,.975])
            rows.append(dict(vs=name,metric='TP' if y else 'FP',change=delta[d.y==y].sum(),lo=lo,hi=hi))
    ci=pd.DataFrame(rows)
    print(ci.to_string(index=False))
    ci.to_csv(DEST/'final_intervals.csv',index=False)
    assert len(out)==2764 and out.new_ratio.notna().all() and out.index.is_unique

if __name__=='__main__':
    with threadpool_limits(limits=1):
        summarize()
