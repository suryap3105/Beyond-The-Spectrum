"""Integration, budget, time, label, independent arithmetic and replay tests."""
from repair.common import *
from repair.baseline import truncate,modes
from repair.freeze import sha
from repair.spectra import S,R
from scipy.spatial import cKDTree
from sklearn.metrics import brier_score_loss,average_precision_score
from evaluate import select
from fits import inputs
import json,sys,subprocess
B=Path('verification/v2')

def verify():
    p,x=inputs()
    assert p.parent.is_unique and p.parent.nunique()==len(x)==5093
    assert (p.family.eq('Ibc')==p.label.isin(['SN Ib','SN Ic','SN Ic-BL','SN Ib/c'])).all()
    a,d=np.deg2rad(p[['ra','dec']].values.T)
    pos=np.c_[np.cos(a)*np.cos(d),np.sin(a)*np.cos(d),np.sin(d)]
    close=cKDTree(pos).query_pairs(np.deg2rad(10/3600))
    assert not close
    fold=pd.read_csv(M/'folds.csv')
    for _,g in fold.groupby('fold'):
        t=g[g.role=='train'];v=g[g.role=='assessment']
        assert g.parent.is_unique and t.start.max()+90<v.start.min() and t.status.eq('train').all()
    w=pd.read_csv(M/'windows.csv')
    for days in (7,14,30,60):
        df=w[w['mode']==f'day{days}']
        assert len(df) and (df['last']<=days).all()
        for parent,y in x.items():
            measured=truncate(y,'day'+str(days),parent)
            extra=np.array([[y[0,0]+days+.001,0,9999,.001]])
            assert np.array_equal(measured,truncate(np.vstack([y,extra]),'day'+str(days),parent))
    assert not select([1]*11).any() and select([1]*9+[0,0]).sum()==9
    r=pd.read_csv(M/'predictions.csv')
    y=p.set_index('parent')
    assert np.array_equal(r.label,y.loc[r.parent].label) and np.array_equal(r.y,r.family.eq('Ibc').astype(int))
    m=pd.read_csv(M/'metrics.csv')
    for (design,s,o),g in r.groupby(['design','survey','origin']):
        tab=m[(m.design==design)&(m.survey==s)&(m.origin==o)].set_index('model')
        for arm,item in tab.iterrows():
            k=sum(z.nlargest(10,arm,keep='all')[arm].size for _,z in g.groupby('year'))
            h=sum(v.y[select(v[arm])].sum() for _,v in g.groupby('year'))
            assert k>=item.selected and h==item.hits
            np.testing.assert_allclose([item.brier,item.ap],[brier_score_loss(g.y,g[arm]),average_precision_score(g.y,g[arm])],atol=1e-10)
    for s in ['ATLAS','ZTF']:
        outer=pd.read_csv(Q/(s+'_3.csv'))
        for i in range(3):
            inner=pd.read_csv(Q/f'{s}_{i}.csv')
            assert inner.parent.is_unique and set(inner.parent)==set(outer[outer.role=='train'].parent)
        assert outer.parent.is_unique
        assert y.loc[outer[outer.role=='train'].parent].end.max()<y.loc[outer[outer.role=='validation'].parent].start.min()
    v=pd.read_csv(Q/'shapley.csv')
    np.testing.assert_allclose(v.score,v.reference+v[['sampling','quality','colour','evolution','width','decline']].sum(1),atol=2e-11)
    sage=pd.read_csv(R/'sage.csv')
    for f,k in [('primary','archive'),('alternate','alternative')]:
        prev=sage[sage.redshift_source==k].set_index('spec')
        run=pd.read_csv(S/(f+'.csv')).set_index('file').loc[prev.index]
        for field in ['type','subtype','match_quality','best_template']:
            assert run[field].eq(prev[field]).all()
        np.testing.assert_allclose(run.Q_cluster,prev.Q_cluster,atol=1e-12)
    legacy=json.loads((B/'inputs.json').read_text())['files']
    changed=[k for k,h in legacy.items() if sha(k)!=h]
    assert not changed,changed
    old=pd.read_csv('output/explain/cases.csv').set_index('parent')
    comp=pd.read_csv(E/'comparison.csv').query("design=='exposed'").set_index('parent').loc[old.index]
    for k in ['OANet','Villar']:np.testing.assert_allclose(comp[k],old[k],atol=1e-10)
    for tag in ['base','thin','blackout','day30','depth','red_only']:
        rows=w[(w.design=='exposed') if 'design' in w else ((w.survey==w.origin)&(w.year>=2021))]
        np.testing.assert_allclose(rows[rows['mode']==tag].set_index('parent').loc[old.index].OANet,old['p_'+tag],atol=2e-10)
    assert len(comp)==3414
    result=dict(parents=len(p),close_pairs=len(close),folds=fold.fold.nunique(),future_sentinel_checks=4*len(x),
         case_rows=len(comp),original_stress_reproductions=6*len(comp),labels='unchanged',tie_rule='pass',
         metrics_verified=len(m),previous_files_verified=len(legacy),attribution_checks=len(v),historic_sage=len(sage))
    print(result,flush=True)
    (B/'checks.json').write_text(json.dumps(result,indent=2))
def replay(root):
    results={}
    for folder in (S,Q,V,E,M):
        for f in sorted(folder.rglob('*')):
            if not f.is_file() or (f.suffix=='.md' and folder!=S):continue
            if f.name.startswith('.'):continue
            assert (root/f).is_file(),f
            assert sha(root/f)==sha(f),f
            results[f.as_posix()]=sha(f)
    for f in [B/'curve_refit.json',Path('audit/SPECTRAL_RECONCILIATION.md'),Path('audit/FOUR_DISPUTED_CASES.md')]:
        assert sha(root/f)==sha(f)
        results[f.as_posix()]=sha(f)
    print('Replay checks',len(results))
    (B/'reproduction.json').write_text(json.dumps(dict(count=len(results),matched=results),indent=2))
if __name__=='__main__':
    assert __debug__
    verify()
    if len(sys.argv)>1:replay(Path(sys.argv[1]))
