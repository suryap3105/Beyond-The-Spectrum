"""Trace one illustrative ExtraTrees path, with thresholds in original units."""
from controls import *
import json
def run():
    h,y,modes,res=load()
    z=np.load(C/'replay_inputs.npz')
    x=z['x'][z['modes'].tolist().index('guard'),:len(h)]
    old=np.load(P/'control_scores.npz')
    assert np.array_equal(h.index,old['ids']) and np.array_equal(h.index,z['ids'][:len(h)])
    ok=old['ok']
    masks=np.load(root/'v101_102e/results/repair_oof.npz')
    keys=('g_log1p_nights g_max_SNR g_negative_fraction g_log10_median_error '
          'r_log1p_nights r_max_SNR r_negative_fraction r_log10_median_error '
          'age rise phase dm15r dm30r dm15g lag shoulder color dcolor15 dcolor30 '
          'u_age u_rise u_phase u_dm15r u_dm30r u_dm15g u_lag u_shoulder u_color u_dcolor15 u_dcolor30 u_mg u_mr ess discrepancy '
          'first_gr median_gr last_gr first_gr_error gr_change gr_slope gr_slope_error gr_change_error '
          'anchored_color anchored_change15 anchored_change30 anchored_color15 anchored_color30 '
          'error0 weight0 residual0 se0 error15 weight15 residual15 se15 error30 weight30 residual30 se30 n_pairs span_pairs').split()
    assert len(keys)==61 and keys[94-60]=='first_gr'
    for k in range(5):
        rot=np.load(root/f'v102s/results/rotations/rot{k:02}.npz')
        tr=ok&h.index.isin(masks['ids'][rot['tr']]);te=ok&h.index.isin(masks['ids'][rot['ix']])
        assert not (tr&te).any()
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                            ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=735+k,n_jobs=1))
        model.fit(x[tr],y[tr])
        p=model.predict_proba(x[te]);np.testing.assert_allclose(p,old['trees121'][te],rtol=1e-10)
        imp,scale,forest=model.steps[0][1],model.steps[1][1],model.steps[2][1]
        cols=np.flatnonzero(np.isfinite(imp.statistics_))
        for j,i in enumerate(np.flatnonzero(te)):
            if y[i]!=2 or p[j].argmax()!=0 or not np.isfinite(x[i,94]):continue
            v=scale.transform(imp.transform(x[i:i+1]))
            probs=np.array([t.predict_proba(v)[0] for t in forest.estimators_])
            np.testing.assert_allclose(probs.mean(axis=0),p[j])
            for a,tree in enumerate(forest.estimators_):
                t=tree.tree_;nodes=tree.decision_path(v).indices
                if not 4<=len(nodes)<=7:continue
                js=t.feature[nodes[:-1]];fs=cols[js]
                if np.min(fs)<60 or not any(94<=col<=99 for col in fs) or not np.isfinite(x[i,fs]).all():continue
                path=[]
                for b,node in enumerate(nodes):
                    counts=np.rint(t.value[node][0]/t.value[node][0].sum()*t.n_node_samples[node]).astype(int)
                    assert counts.sum()==t.n_node_samples[node]
                    s=dict(node=int(node),Ia_II_Ibc=counts.tolist())
                    if b<len(nodes)-1:
                        col=fs[b];f=js[b];limit=t.threshold[node]*scale.scale_[f]+scale.mean_[f]
                        assert (x[i,col]<=limit)==(nodes[b+1]==t.children_left[node])
                        s.update(feature=keys[col-60],col=int(col),observed=float(x[i,col]),threshold=float(limit),branch='<=' if x[i,col]<=limit else '>')
                    path.append(s)
                np.testing.assert_allclose(counts/counts.sum(),probs[a])
                result=dict(selection='First fold, event, tree in index order with a true Ibc assigned highest mean Ia, a measured color, 3-6 readable splits in columns 60-120 including a color value, no imputed split inputs. Educational example only.',fold=k,tree=a+1,parent=str(h.index[i]),truth=str(h.iloc[i].subtype),path=path,tree_Ia_II_Ibc=probs[a].tolist(),forest_Ia_II_Ibc=p[j].tolist(),trees_argmax=np.bincount(probs.argmax(axis=1),minlength=3).tolist(),trees_no_Ibc_in_leaf=int((probs[:,2]==0).sum()))
                print(json.dumps(result,indent=2))
                (P/'tree_path.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
                return
    raise AssertionError('No qualifying example')
if __name__=='__main__':run()
