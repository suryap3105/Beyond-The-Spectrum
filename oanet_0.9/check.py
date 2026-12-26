"""Separate arithmetic implementation, not external peer review. Uses only archived CSVs."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import brier_score_loss,average_precision_score,roc_auc_score

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
def read(table):
    return pd.read_csv(R/(table+'.csv'))

def verify():
    n=0
    def test(ok,reason):
        nonlocal n
        if not ok:
            raise AssertionError(reason)
        n+=1
    def near(a,b):
        test(np.isclose(a,b,rtol=0,atol=1e-11,equal_nan=True),f'{a} versus {b}')
    p=read('parents')
    test(p.parent.is_unique,'cross-survey duplicate')
    test((p.end-p.start).between(0,90.0000001).all(),'deadline')
    test(p[p.status=='train'].end.max()<59215<=p[p.status=='later'].start.min(),'chronology')
    test((p[p.status=='train'].start+90<59215).all(),'embargo')
    # Independent pairwise great-circle check with the spherical cosine rule in chunks.
    r,b=np.radians(p.ra.to_numpy()),np.radians(p.dec.to_numpy())
    for lo in range(0,len(r),256):
        ii=np.arange(lo,min(lo+256,len(r)))
        dot=np.sin(b[ii,None])*np.sin(b)+np.cos(b[ii,None])*np.cos(b)*np.cos(r[ii,None]-r)
        dot[np.arange(len(ii)),ii]=-1
        test(dot.max()<np.cos(np.deg2rad(10/3600)),'near match')
    scores=read('predictions')
    metrics=read('metrics')
    intervals=read('intervals')
    labels=read('evidence')
    targeted=read('targeted_audit')
    test(set(labels.parent)==set(p.parent),'coverage')
    test(len(targeted)==140 and targeted.parent.nunique()==137,'review denominator')
    test(targeted.independent_adjudication.eq('UNVERIFIED').all(),'false certification')
    test(targeted.position_ok.all() and targeted.max_offset_arcsec.max()<=3,'coordinate screen')
    test(targeted.cross_boundary.any(),'conflicts unexpectedly missing')
    test(targeted.groupby('survey').size().to_dict()==dict(ATLAS=74,ZTF_R3=66),'audit sizes')
    test(not scores.parent.isin(p[p.status=='train'].parent).any(),'train overlap')
    checks={}
    for panel,g in scores.groupby('panel'):
        g=g.reset_index(drop=True)
        test(g.parent.is_unique,'duplicated scores')
        test(set(g.parent)==set(p[(p.status=='later')&(p.survey==g.survey.iloc[0])].parent),'missing scores')
        test(g.label.isin(['SN Ib','SN Ic','SN Ic-BL','SN Ib/c']).eq(g.y).all(),'target')
        for s in [19,41,73,101,137]:
            test(np.allclose(g['OANet_'+str(s)],(g['AugJoint_'+str(s)]+g['AugShape_'+str(s)])/2),'blend')
        for arm in ['Villar','OANet']:
            test(np.allclose(g[arm],g[[arm+'_'+str(s) for s in (19,41,73,101,137)]].mean(axis=1)),'seeds')
        for rec in metrics[(metrics.panel==panel)&(metrics.group=='all')].itertuples():
            y=g.y
            z=g[rec.arm]
            near(brier_score_loss(y,z),rec.Brier)
            near(average_precision_score(y,z),rec.AP)
            near(roc_auc_score(y,z),rec.AUROC)
            rank=g.groupby('year')[rec.arm].rank(ascending=False,method='max')
            near(sum(rank<=10),rec.reviews)
            near(y[rank<=10].sum(),rec.hits)
            near(y.sum()-rec.hits,rec.missed)
        ci=intervals[(intervals.panel==panel)&(intervals.group=='all')&(intervals.arm=='gain')].set_index('metric')
        # Expand sampled rows directly, without the main implementation's multiplicity matrices.
        diff=(g.Villar-g.y)**2-(g.OANet-g.y)**2
        rng=np.random.default_rng(901)
        draws=[]
        by_year=[x.index.to_numpy() for _,x in g.groupby('year')]
        for _ in range(40):
            idx=np.column_stack([rng.choice(j,size=(100,len(j))) for j in by_year])
            draws.extend(diff.to_numpy()[idx].mean(axis=1))
        near(diff.mean(),ci.loc['Brier','value'])
        near(np.percentile(draws,2.5),ci.loc['Brier','lo'])
        near(np.percentile(draws,97.5),ci.loc['Brier','hi'])
        test(ci.valid.eq(4000).all(),'incomplete resampling')
        checks[panel]=dict(brier_gain_supported=bool(ci.loc['Brier','lo']>0),
                           discovery_gain_supported=bool(ci.loc['hits','lo']>0))
    a=read('adapted_predictions')
    z=scores[scores.panel=='Transfer'].set_index('parent').loc[a.parent]
    from scipy.special import expit,logit
    for m in read('adaptation').itertuples():
        near(m.n,len(p[(p.survey=='ZTF')&(p.status=='train')]))
        v=expit(m.intercept+m.slope*logit(z[m.arm].clip(.0001,.9999)))
        test(np.allclose(v,a[m.arm]),'calibration reconstruction')
    result=dict(arithmetic_checks=n,status='PASS',inference=checks,independent_human_labels='UNVERIFIED',
                external_statistics='UNVERIFIED',release='RESEARCH_ONLY')
    print(json.dumps(result,indent=2))
    (ROOT/'output').mkdir(exist_ok=True)
    (ROOT/'output/checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':
    verify()
