"""Export a label-free exposure index for later screens and measure the actual training coverage."""
from identify_a import *
from lookup_a import lookup
from visits_a import pairs

def exposure():
    # Keep the two catalogues separate. A spatial candidate is not an asserted alias.
    c=df(R/'candidate_screen.csv')
    c['aliases']=['|'.join(sorted(B.aliases(r.parent,re.sub(r'\s{2,}','|',str(r.alias_list)) if pd.notna(r.alias_list) else ''))) for r in c.itertuples()]
    c['archive']='spectra'
    c['identity']=c.parent
    d=lookup(False).rename(columns={'meanra':'ra','meandec':'dec','oid':'identity'})
    d['aliases']=d['identity']
    d['archive']='position_search'
    cols=['archive','identity','aliases','ra','dec']
    g=pd.concat([c[cols],d[cols]],ignore_index=True)
    g['V11_eligible']=False
    assert not g.duplicated(['archive','identity']).any() and g.notna().all().all()
    return g

def coverage():
    v=df(R/'sparse_training.csv')
    data=np.load(R/'sparse_training.npz',allow_pickle=False)
    assert np.array_equal(data['ids'],v.index)
    rows=[]
    for i,(oid,x) in enumerate(v.iterrows()):
        row=dict(object_id=oid,truth=x.truth,year=int(x.year),field_known=pd.notna(x.field))
        for name in ['base','full']:
            j,k=data[name+'_offsets'][i:i+2]
            d=data[name][j:k];p=pairs(d,x.MWEBV)
            row.update({name+'_n':len(d),name+'_g':sum(d[:,1]==0),name+'_r':sum(d[:,1]==1),
                        name+'_both':len(np.unique(d[:,1]))==2,name+'_pairs':len(p),
                        name+'_repeat':len(p)>1 and np.ptp(p[:,0])>=5})
        rows.append(row)
    data.close()
    return pd.DataFrame(rows)

def verify():
    idx=pd.read_csv(R/'screen_exclusions.csv')
    pd.testing.assert_frame_equal(exposure(),idx,check_dtype=False,rtol=0,atol=1e-10)
    a=df(R/'eligibility.csv')
    assert B.veto(a,idx).all()
    dummy=a.copy()
    dummy['parent']='unknown'
    dummy.index=['unknown']*len(dummy)
    assert B.veto(dummy,idx).all()
    c=pd.read_csv(R/'training_coverage.csv')
    pd.testing.assert_frame_equal(coverage(),c,check_dtype=False)
    assert np.array_equal(c.object_id,df(R/'sparse_training.csv').index)
    alt=df(R/'new_visits.csv').loc[c.object_id]
    assert np.array_equal(c.full_pairs,alt.n1) and np.array_equal(c.base_pairs,alt.n0)
    assert np.array_equal(c.full_repeat,alt.repeat1) and np.array_equal(c.base_repeat,alt.repeat0)
    print('Verified',len(idx),'catalogue records for onward exclusion and',len(c),'new sparse coverage profiles',flush=True)
if __name__=='__main__':
    exposure().to_csv(R/'screen_exclusions.csv',index=False)
    coverage().to_csv(R/'training_coverage.csv',index=False)
    verify()
