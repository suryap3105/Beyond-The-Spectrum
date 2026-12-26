"""Validation of unmatched, matched and constrained estimates on fully hidden nights."""
from core_c import *
from scipy.stats import binomtest
def evaluate_color():
    h=records();outside=df(R/'external_screen.csv').query("reason=='eligible'")
    a=pd.read_csv(R/'hidden_colors.csv');n=len(a)
    assert a.i.is_unique
    sparse=np.r_[~h.quality.values,outside['sparse'].eq(True).values]
    # Cells use cadence available after removing the held night. The full quality flag is reporting only.
    a['cell']=np.select([a.n_pairs.eq(0),a.between],['unpaired','interior'],default='edge')
    a['sparse_flag']=sparse[a.i];a['outside']=a.i>=N
    v=a.i.to_numpy()
    for model,sd in [('observer','sd'),('corrected','adapt_sd')]:
        a[model+'_err']=abs(a[model]-a.truth)
        a[model+'_ratio']=a[model+'_err']/np.hypot(a[sd],a.err)
        for k in range(6):
            if k<5:
                tr,_,_,te=roles(h,k)
                train=np.isin(v,tr);test=np.isin(v,te)
            else:train=v<N;test=v>=N
            for cell in a.cell.unique():
                u=a.cell.eq(cell).to_numpy()
                z=a[model+'_ratio'][train&u].to_numpy()
                assert len(z)>=35
                c=np.sort(z)[int(np.ceil(.90*(len(z)+1)))-1]
                a.loc[test&u,model+'_width']=c*np.hypot(a.loc[test&u,sd],a.loc[test&u,'err'])
        assert a[model+'_width'].notna().all()
    dump(a,'color_residuals')
    rows=[]
    rng=np.random.default_rng(102868)
    for name,ix in [('development',v<N),('natural_sparse',(v<N)&a.sparse_flag),('controls',v>=N),('control_sparse',(v>=N)&a.sparse_flag),
            ('sparse_Ibc',np.isin(v,np.flatnonzero((~h.quality.values)&h.truth.eq('Ibc').values))),
            ('unpaired',(v<N)&a.n_pairs.eq(0)),('edge',(v<N)&a.cell.eq('edge')),('interior',(v<N)&a.between),
            ('sparse_with_linear',(v<N)&a.sparse_flag&a.linear.notna()),('control_with_linear',(v>=N)&a.linear.notna())]:
        b=a[ix]
        for tag in ['observer','corrected','linear','no_limits']:
            c=b.dropna(subset=[tag]);err=abs(c[tag]-c.truth)
            if len(c)==0:continue
            delta=(err-c.observer_err).values
            l,u=np.quantile(delta[rng.integers(len(c),size=(1000,len(c)),dtype=np.int32)].mean(1),[.025,.975])
            row=dict(group=name,key=tag,eligible=len(b),covered=len(c),median=err.median(),mean=err.mean(),p90=err.quantile(.9),delta=delta.mean(),lower=l,upper=u)
            if tag in ['corrected','observer']:
                width=c[tag+'_width'];row.update(coverage90=(err<=width).mean(),halfwidth90=width.median())
            rows.append(row)
    x=pd.DataFrame(rows)
    dump(x,'color_metrics')
    print(x.query("group in ['natural_sparse','control_sparse','sparse_Ibc']").round(4).to_string(index=False))
if __name__=='__main__':evaluate_color()
