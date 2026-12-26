"""Recheck the exported explanations against locked data without access to raw light curves."""
import sys,json,re
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from audit.paths import GROUPS
from audit.quantum import PAIRS

def table(k,where='output/explain'):
    return pd.read_csv(root/where/(k+'.csv'),float_precision='round_trip')
def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
def main():
    if not __debug__:raise RuntimeError('Run checks without optimization')
    d=table('cases').set_index('parent')
    assert len(d)==d.index.nunique()==3414
    locks=table('predictions','results')
    locks=locks[locks.panel!='Transfer'].set_index('parent').loc[d.index]
    for k in ['OANet','Villar','n','year','y','AugShape','AugJoint']:
        equal(d[k],locks[k])
    for k in ['survey','label','family']:assert d[k].equals(locks[k])
    assert d.selected.sum()==60 and d[d.selected].y.sum()==29
    assert d.decision.eq('Missed Ibc').sum()==152
    assert d.decision.eq('Selected control').sum()==31
    assert len(table('priority'))==sum(d.selected|d.base_selected|d.y.eq(1)|d.prior_boundary_conflict.eq(True))
    assert d.summary.notna().all() and d.summary.nunique()==len(d)
    assert d.seed_votes.between(0,5).all() and d.stress_votes.between(0,5).all()
    assert d['rank'].eq(locks.groupby(['survey','year']).OANet.rank(method='max',ascending=False)).all()
    assert d.selected.eq(d['rank']<=10).all() and d.base_selected.eq(d.vrank<=10).all()
    equal(d.boundary_gap,d.OANet-d.loc[d.boundary_case,'OANet'].values)
    contrasts=table('contrasts').set_index('parent')
    assert contrasts.index.equals(d.index) and contrasts.boundary_case.equals(d.boundary_case)
    rivals=d.loc[d.boundary_case]
    for k in ['survey','year']:assert (d[k].values==rivals[k].values).all()
    equal(contrasts.boundary_rank,np.where(d.selected,11,10))
    equal(contrasts.boundary_rank,rivals['rank'])
    equal(contrasts.boundary_score,rivals.OANet)
    for k in GROUPS:
        equal(contrasts['contrast_'+k],d['path_'+k]-rivals['path_'+k].values)
        equal(contrasts['contrast_'+k],d['contrast_'+k])
    equal(contrasts[['contrast_'+k for k in GROUPS]].sum(axis=1),d.boundary_gap)
    equal(contrasts.boundary_gap,d.boundary_gap)
    equal(d.gain,(d.y-d.Villar)**2-(d.y-d.OANet)**2)
    equal(d.opposite_gain,(1-d.y-d.Villar)**2-(1-d.y-d.OANet)**2)
    equal(d.root+d[['path_'+k for k in GROUPS]].sum(axis=1),d.OANet)
    equal(d.root+table('features').set_index('parent').loc[d.index].sum(axis=1),d.OANet)
    equal(d.q_reference+d[['shap_'+k for k in PAIRS]].sum(axis=1),d.q_score)
    equal(d.q_score+d.q_residual,d.OANet)
    assert d.q_similarity.between(0,1.00000001).all()
    teachers=table('teachers').set_index('parent')
    train=table('parents','results').query("status=='train'").set_index('parent')
    assert len(teachers)==1679 and set(teachers.index)==set(train.index) and set(d.index).isdisjoint(teachers.index)
    assert teachers.survey.equals(train.loc[teachers.index,'survey'])
    assert np.array_equal(teachers.loc[d.q_nearest,'survey'].values,d.survey.values)
    assert d.q_missing.between(0,12).all()
    for mode in ['base','day30','red_only','blackout','thin','depth']:
        assert d['p_'+mode].between(0,1).all()
        assert d['n_'+mode].between(1,d.n).all()
        if mode!='base':
            equal(d['rank_'+mode],d.groupby(['survey','year'])['p_'+mode].rank(method='max',ascending=False))
    flags=table('evidence_review')
    assert len(flags)==flags.parent.nunique()==257 and flags.independent.eq('UNVERIFIED').all()
    assert set(flags.parent)-set(d.index)==set(table('other_targets').parent)
    assert d.prior_boundary_conflict.eq(True).sum()==15
    for s,g in d.groupby('survey'):
        metrics=table('fidelity')
        for r in metrics[(metrics.survey==s)&(metrics.subset=='all')].itertuples():
            equal((g[r.method]-g.OANet).abs().mean(),r.mae)
        z=table('decomposition').query("survey==@s").groupby('partition')
        equal(z.contribution.sum(),g.gain.mean())
        assert z.n.sum().eq(len(g)).all()
        for row in table('interventions').query("survey==@s").itertuples():
            equal(((g['p_'+row.intervention]-g.y)**2).mean(),row.brier)
    site=(root/'output/explain/index.html').read_text(encoding='utf8')
    assert '@@CASES@@' not in site and 'src="http' not in site
    assert len(json.loads(site.split('const cases=',1)[1].split(',light=',1)[0]))==len(d)
    guide=(root/'audit/HEURISTICS.md').read_text(encoding='utf8')
    names={k for flags in d['flags'].dropna() for k in flags.split('|')}
    assert len(names)==29 and all('`'+k+'`' in guide for k in names)
    for md in [*(root/'audit').glob('*.md'),root/'SOURCES.md',root/'spectral/README.md',root/'spectral/REVIEW_RESPONSE.md']:
        for link in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf8')):
            if link.startswith(('http:','https:','#')):continue
            assert (md.parent/link.split('#')[0]).exists(),(md,link)
    print('PASS  3,414 case explanations, 1,679 training targets, both attribution sums, perturbations, evidence and links')
if __name__=='__main__':main()
