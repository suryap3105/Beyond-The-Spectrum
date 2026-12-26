"""Cross-check the graph study artifacts without retraining."""
from common import *
import re,hashlib,ast
def run():
    h,y,x,q,s=data();t=y==2
    assert np.bincount(y).tolist()==[1147,236,81]
    tags=['comparison','neighbors','visits','routed','leaf_size','sensitivity','swap']
    f=[];scores={};test=[];summary=[]
    for tag in tags:
        tab=pd.read_csv(G/(tag+'.csv')).set_index('model')
        a=np.load(G/(tag+'.npz'));d=np.load(G/(tag+'_decisions.npz'))
        assert np.array_equal(a['ids'],h.index) and np.array_equal(a['y'],y)
        cuts=pd.read_csv(G/(tag+'_cutoffs.csv'),float_precision='round_trip')
        for key,row in tab.iterrows():
            assert key not in scores
            p=a[key];scores[key]=p;r=d[key]
            assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
            assert np.isclose(ap(t,p[:,2]),row.AP) and np.isclose(low(t,p[:,2]),row.low)
            assert sum(r&t)==row.transfer_TP and sum(r&~t)==row.transfer_FP
            assert np.isclose(row.macro_argmax,f1_score(y,p.argmax(1),average='macro'))
            coef=cuts[cuts.model==key].set_index('fold').threshold
            assert len(coef)==5 and np.array_equal(p[:,2]>=h.fold.map(coef).values,r)
            summary.append(dict(experiment=tag,model=key,**row.to_dict()))
    assert np.allclose(scores['frozen'],q[:,:3])
    e=scores['ET_flat'];assert (e[t].argmax(1)==0).all() and not (e.argmax(1)==2).any()
    assert np.allclose(scores['ETpair_Ia'][:,2],(1-q[:,0])*e[:,2]/(e[:,1]+e[:,2]))
    for k,tr,ca,th,te in rotations(h):
        test.extend(te);assert len(np.unique(np.r_[tr,ca,th,te]))==sum(map(len,[tr,ca,th,te]))
    assert sorted(test)==list(range(len(y)))
    sig=pd.read_csv(G/'topologies.csv');assert (sig.classes>1).sum()==779 and sum(t&(sig.classes>1).values)==57
    assert len(pd.read_csv(G/'correlations.csv'))==1210
    assert len(pd.read_csv(G/'permutation_draws.csv'))==440
    changes=pd.read_csv(G/'contrasts.csv')
    tab=table(summary,'all_scores').set_index('model')
    for a in changes.itertuples():
        assert np.isclose(a.delta,tab.loc[a.model,a.metric]-tab.loc[a.reference,a.metric])
    for path in G.glob('*.py'):ast.parse(path.read_text(encoding='utf8'))
    for path in G.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf8')):
            assert link.startswith('https://') or (G/link).is_file(),link
    z={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(G.iterdir()) if p.suffix in ('.py','.csv','.npz','.md')}
    import json
    (G/'hashes.json').write_text(json.dumps(z,indent=2)+'\n',encoding='utf-8')
    print('Verified',len(scores),'score sets, five disjoint test folds,',len(changes),'contrasts,',len(z),'hashed artifacts.')
if __name__=='__main__':run()
