"""Original OANet split, 90-day detections, testing relative and redshift-assisted models."""
import warnings
from common import OUT, OA, pd, np, SEEDS, encode, fit_arm, stats
from features import shape
from fits import inputs,thin
from models import ALL
from learn import comparisons
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits

CL=['Ia','II','Ibc']
GRID=np.array([-15.,-7.,0.,7.,15.,25.,35.,50.,65.])


def meta():
    p,curves=inputs()
    p=p.set_index('parent')
    assert p.index.is_unique and len(p)==len(curves)==5093
    assert (p.loc[p.status=='train','start']+90<59215).all()
    assert (p.loc[p.status=='later','start']>=59215).all()
    root=OUT.parent
    a=pd.read_csv(root/'observation_aware_v07_followup/inputs/ATLAS100_catalog.csv',index_col='TNS Name')
    d=pd.read_parquet(root/'oanet_0.8/data/processed/development.parquet',columns=['oid','parent','ebv'])
    d=d.drop_duplicates('parent').set_index('parent')
    spec=pd.read_csv(root/'v10/inputs/dataset_spec_pruned.csv',index_col='NAME')
    atlas=p.survey=='ATLAS'
    p['oid']=p.index.map(d.oid)
    p['z']=np.where(atlas,p.index.map(a.filter(like='Redshift adopted').iloc[:,0]),p.oid.map(spec.Z))
    p.loc[~p.z.between(.0001,.5),'z']=np.nan
    p['zp']=np.where(atlas,23.9,27.5)
    for b in range(2):
        p['ext'+str(b)]=np.where(atlas,p.index.map(a[['A_c (derived)','A_o (derived)'][b]]),
                                 p.index.map(d.ebv)*[3.30,2.29][b])
    p['y']=(p.family=='Ibc').astype(int)
    return p,curves


def truncated(k,x):
    assert np.all(np.diff(x[:,0])>=0) and x[-1,0]-x[0,0]<=90
    return [dict(parent=k,view='d'+str(day),**shape(x[x[:,0]-x[0,0]<=day])) for day in (14,30,60)]


def morphology(table,m):
    # Exclude registry, names, position, class, year, discovery and host metadata.
    # Small-z luminosity-distance approximation, diagnostic only.
    out={}
    dm=25+5*np.log10(4282.75*m.z*(1+.775*m.z))
    for b in range(2):
        pre='shape_'+str(b)+'_'
        val=[table[pre+str(j)] for j in range(9)]
        out[f'mag{b}']=m.zp-2.5*np.log10(table['level_'+str(b)])-m['ext'+str(b)]
        out[f'dist{b}']=out[f'mag{b}']-dm
        for j,(l,r) in enumerate([(2,4),(3,5),(4,6),(5,7),(6,8),(3,6)]):
            out[f'drop{b}_{j}']=-2.5*np.log10(val[r]/val[l])
        out[f'bend{b}']=out[f'drop{b}_1']-out[f'drop{b}_3']*18/25
        out[f'shoulder{b}']=val[5]-(val[4]+val[6])/2
        out[f'fall{b}']=table[pre+'early']-table[pre+'late']
        for j in [0,1,3,4,5,6,7,8]:
            out[f'contrast{b}_{j}']=val[j]/val[2]
    out['dustcolour']=out['mag0']-out['mag1']
    for j in range(9):
        out[f'colour{j}']=table['shape_colour'+str(j)]-m.ext0+m.ext1
    for j in (2,3,4,5,6):
        out[f'curve{j}']=out[f'colour{j}']-out[f'colour{j-1}']
    out['dist_z']=m.z
    return pd.DataFrame(out,index=table.index)


def template(x,centers):
    # Profile a common amplitude across both filters, searching peak offsets and stretches.
    # A 7% peak-flux floor prevents a single bright measurement from dominating.
    t,b,y,e=x.T
    peak=y.max()
    red=np.flatnonzero(b==1)
    ref=red[y[red].argmax()] if len(red) else y.argmax()
    offsets=np.arange(-18,19,3)
    phase=(t[None,None,:]-t[ref]-offsets[:,None])/np.array([.8,1.,1.25])[:,None,None]
    phase=phase.reshape(-1,len(t))
    w=1/((e/peak)**2+.07**2)
    y=y/peak
    loss=[]
    for c in centers:
        f=np.where(b==0,np.interp(phase,GRID,c[0]),np.interp(phase,GRID,c[1]))
        amp=(f@(y*w))/np.maximum((f*f)@w,1.e-9)
        err=((y-f*amp[:,None])**2@w)/len(y)
        loss.append(err.min())
    a,h,p=np.log1p(loss)
    return [a,h,p,a-p,h-p,a-h]


def templates(tr,te,curves,training_only=False):
    # Compute class curves without letting a parent enter its own reference.
    keys=[f'shape_{b}_{i}' for b in (0,1) for i in range(9)]
    def bank(rows):
        values=tr.iloc[rows]
        curves=values.groupby('family')[keys].median().reindex(CL).values.reshape(3,2,9)
        for c in curves:
            for band in c:
                sel=np.isfinite(band)
                if sel.any():
                    band[:]=np.interp(GRID,GRID[sel],band[sel])
                else:
                    band[:]=1.
        return curves
    train=np.empty((len(tr),6))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=901).split(tr,tr.family):
        c=bank(a)
        train[b]=[template(curves[k],c) for k in tr.parent.values[b]]
    c=bank(np.arange(len(tr)))
    if training_only:
        return train,c
    test=[]
    for k,v in zip(te.parent,te.view):
        x=curves[k]
        if v=='thin':
            x=thin(x,k)
        elif v.startswith('d'):
            x=x[x[:,0]-x[0,0]<=int(v[1:])]
        test.append(template(x,c))
    return np.vstack([train,test])


def run(survey,frame,p,curves):
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    train=p.index[(p.survey==survey)&(p.status=='train')]
    later=p.index[p.status=='later']
    tr=frame[frame.parent.isin(train)].copy()
    te=frame[frame.parent.isin(later)].copy()
    tr['family']=p.loc[tr.parent,'family'].values
    assert len(tr)==len(train)*5 and not tr.parent.isin(te.parent).any()
    # Rerun the original seeds on the same training order, also testing truncated inputs.
    scores=te[['parent','view']].copy()
    for arm,cols in [('AugShape',('shape_',)),('AugJoint',('shape_','obs_'))]:
        use=[k for k in tr if k.startswith(cols)]
        x,t=encode(tr[use],te[use])
        scores[arm]=np.mean([fit_arm(arm,s,x,tr.family.values,t) for s in SEEDS],axis=0)
    scores['OANet']=(scores.AugShape+scores.AugJoint)/2
    orig=pd.read_parquet(OA/'data/scores.parquet')
    ref=orig[orig.origin==survey][['parent','view']+ALL]
    check=scores.merge(ref,on=['parent','view'],validate='1:1')
    assert len(check)>0 and np.allclose(check.OANet_x,check.OANet_y,atol=1.e-12,rtol=0)
    scores=scores.merge(ref.drop(columns=['OANet','AugShape','AugJoint']),how='left',on=['parent','view'],validate='1:1')
    tr=tr[tr.view=='base'].copy()
    y=tr.family.map(CL.index).values
    both=pd.concat([tr,te],ignore_index=True)
    info=p.loc[both.parent].reset_index()
    extra=morphology(both,info)
    profiles=templates(tr,te,curves)
    shape_cols=both.filter(regex='^shape_').values
    phys=np.column_stack([shape_cols,extra.filter(regex='^(?!dist)').values,profiles])
    distance=np.column_stack([phys,extra.filter(regex='^dist').values])
    assert np.isfinite(profiles).all()
    for name,x in [('shape',shape_cols),('profile',profiles),('phys',phys),('z',distance)]:
        pred=comparisons(x[:len(y)],y,x[len(y):])
        for arm,pr in pred.items():
            scores[name+'_'+arm]=pr[:,2]
    # A fallback avoids treating lack of a catalogue redshift as class evidence at inference.
    scores=scores.join(p,on='parent')
    for arm in ('ET','pair','GBM','blend'):
        scores['fallback_'+arm]=scores['z_'+arm].where(scores.z.notna(),scores['phys_'+arm])
    scores['origin']=survey
    return scores


def main():
    p,curves=meta()
    frame=pd.read_parquet(OA/'data/views.parquet')
    extra=Parallel(n_jobs=4,batch_size=100)(delayed(truncated)(k,curves[k]) for k in p.index[p.status=='later'])
    frame=pd.concat([frame,pd.DataFrame([row for group in extra for row in group])],ignore_index=True)
    print('Views',frame.view.value_counts().to_dict(),flush=True)
    parts=[]
    for survey in ('ATLAS','ZTF'):
        with threadpool_limits(limits=1):
            s=run(survey,frame,p,curves)
        s.to_csv(OUT/(survey+'_scores.csv.gz'),index=False)
        parts.append(s)
        print(survey,'replayed exactly',flush=True)
    all_scores=pd.concat(parts)
    results=[]
    arms=ALL+[k for k in parts[0] if k.startswith(('shape_','profile_','phys_','z_','fallback_'))]
    for (origin,survey,view),g in all_scores.groupby(['origin','survey','view']):
        for arm in arms:
            if g[arm].isna().all():
                continue
            assert g[arm].notna().all() and g.parent.is_unique
            results.append(dict(origin=origin,survey=survey,view=view,arm=arm,**stats(g.y,g.year,g[arm])))
    df=pd.DataFrame(results)
    df.to_csv(OUT/'survey_metrics.csv',index=False)
    print(df.query('origin==survey & view=="base"')[['survey','arm','AP','Brier','R02','hits']].round(4).to_string(index=False))


if __name__=='__main__':
    main()
