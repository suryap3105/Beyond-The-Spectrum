"""Exploratory second-look policies. No labels in queue construction or tie breaking."""
import numpy as np
import pandas as pd
from scipy.special import entr
from fit import ARMS, PLAN, roster
from report import aligned


def orders(ids, h, rbf, quantum):
    """Additional review only. All inputs are same-epoch predictions, no later observations."""
    valid = np.flatnonzero((h[:, 3] >= 0) & (h[:, 3] != 2))
    def sort(score):
        assert np.isfinite(score[valid]).all()
        return valid[np.lexsort((ids[valid], -score[valid]))]
    ranks = dict(H=sort(h[:, 2]), entropy=sort(entr(h[:, :3]).sum(1)),
                 direct_rbf=sort(rbf[:, 6]), direct_quantum=sort(quantum[:, 6]),
                 quantum=sort(quantum[:, 2]))
    # Alternate the two rankings and skip duplicates. First priority goes to RBF.
    combined = zip(ranks['direct_rbf'], ranks['entropy'])
    ranks['alternating'] = np.array(list(dict.fromkeys(j for pair in combined for j in pair)), int)
    assert all(np.array_equal(np.sort(r), valid) for r in ranks.values())
    return ranks


def sensitivity(out):
    h, y, sp, _ = roster()
    ids = h.index[sp].to_numpy(str)
    z = aligned(out/'predictions.npz', ids)
    t = pd.read_csv(out/'events.csv', index_col=0).loc[ids]
    fold = t.fold.to_numpy()
    stable = t.group.eq('always_Ia').to_numpy()
    lost = stable | t.group.eq('other_miss').to_numpy()
    ibc = y[sp] == 2
    rows, effects, lists = [], [], []
    quotas = {'equal21':[4,4,5,4,4], 'equal42':[8,8,10,8,8],
              'historical21':[0,2,2,11,6], 'equal100':[20]*5}
    for arm in ARMS:
        first, rbf, quantum = (z[arm+'__'+key] for key in ('H','rbf','quantum'))
        rankings = orders(ids, first, rbf, quantum)
        for policy, quota in quotas.items():
            if arm != 'H' and policy not in ('equal21', 'equal42'):
                continue
            for name, order in rankings.items():
                chosen = [order[fold[order] == k][:n] for k,n in enumerate(quota)]
                sel = np.concatenate(chosen)
                assert len(set(sel)) == sum(quota) and not (first[sel, 3] == 2).any()
                rows.append(dict(arm=arm, policy=policy, method=name, n=len(sel),
                                 ibc=ibc[sel].sum(), other=(~ibc[sel]).sum(), missed69=lost[sel].sum(),
                                 always45=stable[sel].sum(), **{'fold'+str(k):ibc[g].sum()
                                                               for k,g in enumerate(chosen)}))
                if arm == 'H':
                    for k, group in enumerate(chosen):
                        for position, j in enumerate(group):
                            lists.append(dict(policy=policy, method=name, fold=k, rank=position+1,
                                              oid=ids[j], parent=t.parent.iat[j], truth=t.subtype.iat[j],
                                              group=t.group.iat[j]))
                    if policy in ('equal21', 'equal100') and name != 'alternating':
                        flag = t['review_'+name+'_'+str(sum(quota))].to_numpy()
                        assert set(np.flatnonzero(flag)) == set(sel)
        if arm != 'H':
            continue
        # Re-rank paired resamples of eligible parents within fold. Duplicate draws
        # may occupy repeated slots only in the resampling distribution.
        rng = np.random.default_rng(PLAN['seed'])
        for policy in ('equal21','equal42'):
            counts = {n:np.zeros(2001, dtype=int) for n in rankings}
            for k, capacity in enumerate(quotas[policy]):
                eligible = np.sort(rankings['H'][fold[rankings['H']] == k])
                size = len(eligible)
                mult = np.ones((2001,size), dtype=np.int16)
                mult[1:] = rng.multinomial(size, np.full(size, 1/size), size=2000)
                for method, order in rankings.items():
                    r = order[fold[order] == k]
                    w = mult[:, np.searchsorted(eligible, r)]
                    filled = np.minimum(w.cumsum(1, dtype=np.int32), capacity)
                    counts[method] += (np.diff(filled, axis=1, prepend=0)*ibc[r]).sum(1).astype(int)
            for method, c in counts.items():
                for ref in ('H', 'entropy', 'direct_rbf'):
                    if method == ref:
                        continue
                    delta = c - counts[ref]
                    lo, hi = np.quantile(delta[1:], [.025,.975])
                    effects.append(dict(policy=policy, method=method, reference=ref,
                                        delta=delta[0], lo95=lo, hi95=hi))
    pd.DataFrame(rows).to_csv(out/'review_sensitivity.csv', index=False)
    pd.DataFrame(lists).to_csv(out/'review_queues.csv', index=False)
    pd.DataFrame(effects).to_csv(out/'review_intervals.csv', index=False)

    # Explicitly distinguish rerunning the model, union of alerts and human review.
    alert = t.H_frozen.to_numpy()
    additions = []
    for key in ['quantum','rbf','compact_all90','all90','paired_color']:
        add = t[key+'_frozen'].to_numpy() if key in ('quantum','rbf') else t[key+'_call'].to_numpy() == 2
        selected = (alert | add)
        additions.append(dict(added=key, tp=sum(selected & ibc), fp=sum(selected & ~ibc),
                              precision=ibc[selected].mean(), recall=sum(selected & ibc)/sum(ibc),
                              missed69=sum(selected & lost), always45=sum(selected & stable)))
    pd.DataFrame(additions).to_csv(out/'unions.csv', index=False)
    candidates = t[lost].copy()
    keep = ['parent','subtype','group','barrier','observation_test','n','span','npair',
            'dc','err_dc','p_Ia','p_II','p_Ibc','cut','H_rank','H_false_at_score',
            'quantum_score','quantum_frozen','rbf_score','product_score','review_direct_rbf_21',
            'review_entropy_21','paired_color_call','all30_call','all90_call','compact_all90_call',
            'H_measured','all90_measured','host_live']
    result = candidates[keep].copy()
    for arm in ARMS[1:]:
        result[arm+'_qml_alert'] = (z[arm+'__quantum'][lost, 3] == 2)
    result['review_alternating42'] = result.index.isin([v['oid'] for v in lists
        if v['method']=='alternating' and v['policy']=='equal42'])
    result.sort_values(['group','parent']).to_csv(out/'recovery_map.csv')
