from ab import *
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata

def gap(a,b):
    x,l,h=wil(a.sum(),len(a))
    y,u,v=wil(b.sum(),len(b))
    return x-y,x-y-np.hypot(x-l,v-y),x-y+np.hypot(h-x,y-u)
def auc(y,p):
    k=int(y.sum())
    return (rankdata(p)[y].sum()-k*(k+1)/2)/(k*(len(y)-k))
def run():
    orig,h=before('b_audit.py')
    confirmed('b_prelabel')
    a=pd.read_parquet(D/'b_prelabel/audit.parquet')
    assert a.parent.equals(orig.parent)
    y=families(a)
    tr=a.stage.eq('development');te=~tr
    ibc=y.eq(1)
    assert (ibc[tr].sum(),ibc[te].sum())==(123,107)
    cols=['field_supported','associated','ambiguous','photo','spec','distance','year']
    model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',C=1,max_iter=1000))
    model.fit(a.loc[tr,cols].astype(float),ibc[tr])
    p=model.predict_proba(a.loc[te,cols].astype(float))[:,1]
    scores=pd.DataFrame({'idx':a.idx[te],'p':p})
    target=ibc[te].to_numpy()
    point=roc_auc_score(target,p)
    assert abs(point-auc(target,p))<1.e-12
    rng=np.random.default_rng(1472026)
    groups=[np.flatnonzero(a.year.to_numpy()==yr) for yr in sorted(a.year.unique())]
    shift=a[['east','west']].mean(axis=1).to_numpy()
    host=a.associated.to_numpy(float)
    draw=[]
    for j in range(2000):
        ids=np.concatenate([rng.choice(g,len(g)) for g in groups])
        vi=ids[ids>=924]-924
        draw.append([auc(target[vi],p[vi]),shift[ids].mean(),host[ids].mean()-shift[ids].mean()])
    lo,hi=np.quantile(draw,[.025,.975],axis=0)
    gaps=[]
    for key,mask in [('IIb',y.eq(2)),('all_Ia',y.isin([0,3])),('other_Ia',y.eq(0)),('peculiar_Ia',y.eq(3)),('other_II',y.eq(4))]:
        for role,k in [('development',tr),('comparison',te)]:
            x=a.associated[k&ibc];z=a.associated[k&mask]
            d,l,u=gap(x,z)
            if role=='development':base=d
            rev=bool(d*base<0)
            gaps.append(dict(control=key,role=role,ibc_n=len(x),ibc_host=int(x.sum()),ctrl_n=len(z),ctrl_host=int(z.sum()),
                             gap=d,low=l,high=u,reversed=rev,screen=bool(abs(d)<=.1 or (l<=0<=u and not rev))))
    stats=[]
    subsets=[('all',tr|te),('development',tr),('comparison',te)]+[(str(yr),a.year.eq(yr)) for yr in sorted(a.year.unique())]
    a['hostless']=a.status.eq('apparent_hostless')
    a['bad_radius']=a.status.eq('unresolved_size')
    for name,k in subsets:
        for lab,j in [('all',tr|te),('Ibc',ibc),('IIb',y.eq(2)),('all_Ia',y.isin([0,3])),('other_Ia',y.eq(0)),('peculiar_Ia',y.eq(3)),('other_II',y.eq(4))]:
            v=a[k&j]
            if not len(v):continue
            row=dict(scope=name,family=lab,n=len(v))
            for col in cols[:-1]+['nominal','hostless','bad_radius','ps1_overlap','timely','asof_host','east','west']:
                row.update({col+'_n':int(v[col].sum())},**rate(col,int(v[col].sum()),len(v)))
            stats.append(row)
    flags=[a.field_supported.mean()>=.95,(lo[0]<=.5<=hi[0]) or hi[0]<.60,gaps[1]['screen'] and gaps[3]['screen'],not a.ps1_overlap.any()]
    out=D/'b_results';out.mkdir()
    write(out/'coverage.csv',pd.DataFrame(stats))
    write(out/'contrasts.csv',pd.DataFrame(gaps))
    write(out/'missingness_predictions.csv',scores)
    write(out/'coefficients.csv',pd.DataFrame({'feature':cols,'weight':model[-1].coef_[0]}))
    finish(out,flags=[bool(z) for z in flags],retire=not all(flags),auc=[point,lo[0],hi[0]],shift=[shift.mean(),lo[1],hi[1]],gap=[host.mean()-shift.mean(),lo[2],hi[2]],denominator=3688,
           dates={stage:[str(x.trigger_utc.min()),str(x.trigger_utc.max())] for stage,x in a.groupby('stage')})
    print(flags,point,lo,hi)
if __name__=='__main__':run()
