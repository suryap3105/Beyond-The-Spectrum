"""Post-fit diagnostics only. Original L failure groups have no role in learning or scheduling."""
import numpy as np
import pandas as pd
from scipy.special import entr
from fit import ROOT, NAMES, ARMS, METHODS, frame, roster
from scores import evaluate, ranking, boot

K, L = ROOT/'v101_102k', ROOT/'v101_102l'


def aligned(path, ids):
    z = np.load(path)
    assert np.array_equal(z['ids'], ids)
    return z


def histories(ids, y):
    saved = pd.read_csv(L/'metrics.csv').query("population == 'sparse'").set_index('key')
    entries = {}
    for name in ('augment', 'replay', 'secondary'):
        z = aligned(L/(name+'.npz'), ids)
        for key in z.files:
            if key == 'ids':
                continue
            assert key not in entries
            a = entries[key] = z[key]
            v = saved.loc[key]
            assert (a[:, 3] >= 0).sum() == v.supported
            assert ((a[:, 3] == 2) & (y == 2)).sum() == v.TP
            assert ((a[:, 3] == 2) & (y != 2)).sum() == v.FP
    assert len(entries) == len(saved) == 136
    d = np.stack([a[:, 3] for a in entries.values()])
    q = np.stack([a[:, 2] for a in entries.values()])
    lost = (y == 2) & ~(d == 2).any(0)
    stable = (y == 2) & (d == 0).all(0)
    assert (lost.sum(), stable.sum()) == (69, 45)
    return entries, lost, stable, d, q


def queue(score, eligible, ids, folds, quota):
    rank = np.zeros(len(ids), bool)
    for k, count in enumerate(quota):
        rows = np.flatnonzero(eligible & (folds == k) & np.isfinite(score))
        order = np.lexsort((ids[rows], -score[rows]))
        rank[rows[order[:count]]] = True
    assert rank.sum() == sum(quota)
    return rank


def report(out):
    full, Y, sp, dense = roster()
    h, y = full[sp], Y[sp]
    ids, fold, pos = h.index.to_numpy(str), h.fold.to_numpy(), y == 2
    original, lost, stable, decisions, probs = histories(ids, y)
    z = aligned(out/'predictions.npz', ids)
    fits = pd.read_csv(out/'fits.csv', float_precision='round_trip')
    j = aligned(ROOT/'v103j/pred.npz', ids)
    k = aligned(K/'pred.npz', ids)
    follow = aligned(K/'follow.npz', ids)
    main = {n: z['H__'+n] for n in NAMES}
    main['compact'] = original['compact_H']
    ref = main['H']
    np.testing.assert_allclose(ref[:, :4], original['raw_H'], equal_nan=True, atol=1e-8)
    np.testing.assert_allclose(ref[:, :4], k['H'], equal_nan=True, atol=1e-8)
    a = frame('v103j/features.csv', ids)
    visits = pd.read_csv(K/'visits.csv')
    hv = {name: g.set_index('oid').loc[ids] for name, g in visits.groupby('arm')}
    host = pd.read_csv(K/'hosts.csv').set_index('oid').loc[ids]
    cut = fits[fits.model == 'H'].set_index('fold').loc[fold, 'frozen'].to_numpy()
    ok, orig = ref[:, 3] >= 0, ref[:, 3] == 2
    rate = a.rate_any.to_numpy()
    assert (ref[:, 2] >= cut).tolist() == orig.tolist()
    cc = ref[:, 1]+ref[:, 2]
    ent = entr(ref[:, :3]).sum(1)
    ordinary = h.subtype.isin(['SN Ib','SN Ic']).to_numpy()
    groups = {'always_Ia': stable, 'other_miss': lost & ~stable, 'miss69': lost,
              'ever14': pos & ~lost, 'Ia': y == 0, 'II': y == 1}
    labels = np.select([stable, lost, pos, y == 1],
                       ['always_Ia', 'other_miss', 'ever14', 'II'], default='Ia')
    t = h[['parent', 'subtype', 'source', 'year', 'fold']].copy()
    t.index.name = 'oid'
    t['group'] = labels
    t = t.join(a[['n','ng','span','n_det','snr','brightness','npair','c0','e0','dc',
                  'err_dc','s_g','s_r','j_rate','j_err','overlap','tpeak','phase_sd']])
    t['measured_rate'] = rate
    t['host_live'] = host.live
    t['host_strict_archive'] = host.strict
    t['bands'] = np.where((t.ng == 0) | (t.ng == t.n), 1, 2)
    t[['p_Ia','p_II','p_Ibc','decision']] = ref[:, :4]
    t['H_entropy'] = ent
    t['cut'] = cut
    t['p_cc'] = cc
    t['p_within'] = ref[:, 2]/cc
    t['gap_to_cut'] = cut-ref[:, 2]
    t['barrier'] = np.select([~ok, cut > 1, cc < cut, ~orig],
                              ['unscored','closed_fold','cc_below_cut','within_cc'], 'alert')
    t['L_Ia_calls'] = (decisions == 0).sum(0)
    t['L_II_calls'] = (decisions == 1).sum(0)
    t['L_unscored'] = (decisions == -1).sum(0)
    t['L_best_p'] = pd.DataFrame(probs).max(axis=0).values
    t['L_best_arm'] = np.array(list(original))[np.nan_to_num(probs, nan=-1.).argmax(0)]
    t.loc[t.L_best_p.isna(), 'L_best_arm'] = ''
    t['H_rank'] = t.p_Ibc.rank(method='max', ascending=False)
    t['H_false_at_score'] = [sum((~pos) & (ref[:, 2] >= q)) if np.isfinite(q) else np.nan
                             for q in ref[:, 2]]
    t['observation_test'] = np.select([~ok, t.bands == 1, t.npair == 0, ~rate],
        ['establish second significant night', 'add missing filter', 'obtain precise g/r pair',
         'repeat precise g/r pair at 3-5 days'], 'test independent band or spectrum')
    for arm in ['H','all14','all30','all90']:
        for c in ['attempts','measured','nights','precise']:
            t[arm+'_'+c] = hv[arm][c]

    def save(name, records):
        pd.DataFrame(records).to_csv(out/(name+'.csv'), index=False)

    def changes(flag):
        return dict(tp=sum(flag & pos), fp=sum(flag & ~pos), missed69=sum(flag & lost),
                    always45=sum(flag & stable), ordinary=sum(flag & ordinary),
                    gained=sum(flag & ~orig & pos), lost_H=sum(~flag & orig & pos),
                    added_fp=sum(flag & ~orig & ~pos), removed_fp=sum(~flag & orig & ~pos))

    summary, sub, direct, interventions, reviews, drop = [], [], [], [], [], []
    for name, v in main.items():
        for col, rule in enumerate(['frozen','fpr','joint'] if name != 'compact' else ['frozen'], 3):
            flag = v[:, col] == 2
            summary.append(dict(model=name, rule=rule, population='sparse',
                                **{**evaluate(y, v, col), **changes(flag)}))
            both = dense.copy()
            both[sp, :3], both[sp, 3] = v[:, :3], v[:, col]
            summary.append(dict(model=name, rule=rule, population='combined', **evaluate(Y, both)))
            t[name+'_'+rule] = flag
        t[name+'_score'] = v[:, 2]
        if name in METHODS or name == 'sed':
            direct.append(dict(model=name, **ranking(y, v[:, 6])))
        for label, u in [('rate',rate),('no_rate',~rate),
                         *[(s, h.source.values == s) for s in h.source.unique()],
                         *[('fold'+str(g), fold == g) for g in range(5)]]:
            sub.append(dict(model=name, group=label, **evaluate(y[u], v[u])))
        if name == 'sed':
            continue
        for arm in ARMS:
            w = j[arm+'__compact'] if name == 'compact' else z[arm+'__'+name]
            drop.append(dict(model=name, arm=arm, **{**evaluate(y, w), **changes(w[:, 3] == 2)}))
    save('metrics', summary)
    save('subsets', sub)
    save('direct_margins', direct)
    save('stress', drop)
    save('paired', boot(y, main, list(main)))

    policies = {'H': ref, 'paired_base': j['pair__control'], 'paired_color': j['pair__B'],
                'paired_compact': j['pair__compact'], 'direct': k['direct'],
                'extra_same': k['after_same'], 'extra_opposite': k['after_opposite'],
                'extra_targeted': original['raw_extra_sed'],
                **{a: k[a] for a in ['all14','all30','all90']},
                **{a: follow[a] for a in ['compact_all30','compact_all90']}}
    t = t.copy()
    for name, v in policies.items():
        flag = v[:, 3] == 2
        hist = hv.get(name.removeprefix('compact_'))
        if hist is not None:
            attempts = hist.attempts.sum()
        elif name.startswith('paired'):
            attempts = frame('v101_102j/visits.csv', ids, 'pair').spent.sum()+len(ids)
        else:
            timing = pd.read_csv(L/'timing.csv')
            policy = name.removeprefix('extra_').replace('targeted', 'sed')
            records = timing[timing.context.eq('extra') & timing.policy.eq(policy)]
            assert len(records) == len(ids)
            attempts = records['count'].sum()+len(ids)
        interventions.append(dict(arm=name, attempts=attempts,
            **{**evaluate(y, v), **changes(flag)}, stable_still_Ia=sum(stable & (v[:, 3] == 0)),
            stable_now_II=sum(stable & (v[:, 3] == 1))))
        t[name+'_p'] = v[:, 2]
        t[name+'_call'] = v[:, 3]
    save('observations', interventions)
    # Additional review excludes automatic H alerts. No future evidence enters selection.
    choices = {'entropy': ent, **{name: v[:, 2] for name, v in main.items()}}
    choices.update({'direct_'+n:main[n][:, 6] for n in ('quantum', 'rbf', 'sed')})
    extra = pd.DataFrame(index=t.index)
    for n, quota in [(21,[4,4,5,4,4]), (100,[20]*5)]:
        for name, score in choices.items():
            pick = queue(score, ok & ~orig, ids, fold, quota)
            extra[f'review_{name}_{n}'] = pick
            reviews.append(dict(model=name, slots=n, ibc=sum(pick & pos), non_ibc=sum(pick & ~pos),
                missed69=sum(pick & lost), always45=sum(pick & stable),
                ordinary=sum(pick & ordinary), Ia=sum(pick & (y == 0)), II=sum(pick & (y == 1))))
    save('review', reviews)
    t = pd.concat([t, extra], axis=1)
    t.to_csv(out/'events.csv')
    t[lost].sort_values(['group','parent']).to_csv(out/'missed69.csv')
    t[stable].sort_values('parent').to_csv(out/'always45.csv')
    stats = []
    for name, u in groups.items():
        g = t[u]
        row = dict(group=name, n=len(g), scored=sum(u & ok), ordinary=sum(u & ordinary),
                   single_band=sum(g.bands == 1), no_pair=sum(g.npair == 0),
                   one_pair=sum(g.npair == 1), rate=sum(rate & u), trend=g.j_rate.count(),
                   confident_Ia=sum(g.p_Ia >= .9), ever_II=sum(g.L_II_calls > 0),
                   host_strict=sum(g.host_strict_archive), host_live=sum(g.host_live))
        row.update({s:sum(g.barrier == s) for s in ['unscored','closed_fold','cc_below_cut','within_cc','alert']})
        for c in ['n','span','snr','brightness','c0','dc','phase_sd','p_Ia','p_Ibc','p_cc',
                  'p_within','L_best_p','H_false_at_score','H_rank']:
            a0 = g[c].dropna()
            row['median_'+c] = a0.median() if len(a0) else np.nan
        stats.append(row)
    save('diagnosis', stats)
    fc = pd.read_csv(L/'calibrated_events.csv').join(t.group, on='oid', validate='many_to_one')
    save('forecast', fc.groupby(['model','mode','group']).agg(
        n=('oid','size'), loss=('nll','mean'), coverage68=('in68','mean'),
        coverage95=('in95','mean')).reset_index())
    timing = pd.read_csv(L/'timing.csv')
    timing = timing[timing.context.eq('extra') & timing.policy.isin(['same','opposite','sed','first'])]
    delivery = []
    for arm, g in timing.groupby('policy'):
        g = g.set_index('oid').loc[ids]
        for name, u in groups.items():
            v = g[u]
            delivery.append(dict(group=name, policy=arm, n=len(v), eligible=v.ready.sum(),
                                 attempted=v.attempt.sum(), received=v.success.sum()))
    save('delivery', delivery)
    print(pd.DataFrame(stats).iloc[:, :17].to_string(index=False))
    print(pd.DataFrame(summary).query("population == 'sparse' and rule == 'frozen'")[
        ['model','tp','fp','missed69','always45','AP','low','brier','tp32','need50']].round(5).to_string(index=False))
