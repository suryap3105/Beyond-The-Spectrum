"""Replay model and prediction checks without changing any historical result."""
from common_h import *
import classify_h as fit,predict_h as forecast,risk_h as risk,report_h as report
from sklearn.metrics import average_precision_score
def close(x,y):np.testing.assert_allclose(x,y,atol=1e-9,rtol=0,equal_nan=True)
def table(name):return pd.read_csv(R/(name+'.csv'))
def checked_fold(k,sel):
    b=read(F/f'fold{k:02}.npz');s=K.roles(k)
    assert b['stamp'].item()==B.sha(R/'policy_seal.json')
    for col,key in [('ca','cal'),('th','cut'),('ix','test')]:assert np.array_equal(b[col],s[key])
    bundle=joblib.load(M/f'fit{k:02}.joblib')
    assert bundle['stamp']==B.sha(R/'classifiers_seal.json') and bundle['seed']==K.seed(k)
    tr=s['train'];assert np.array_equal(bundle['groups'][0],tr)
    for i in range(NBOOT):assert np.array_equal(bundle['groups'][i+1],fit.bootstrap(tr,k,i))
    assert len(bundle['models'])==NBOOT+1
    vals=dict(zip(b['keys'],b['values']))
    assert len(vals)==len(b['keys']) and np.isfinite(b['values']).all()
    close(b['values'][:,:,:3].sum(2),1.)
    for v,c in zip(b['values'],b['cutoffs']):close(v,forecast.decide(v[:,:3],c))
    with np.load(A/'predictions'/f'fixed{k:02}.npz') as old:
        prior=dict(zip(old['keys'],old['outputs']))
        for key,v in CONTROLS.items():
            if Z.tag(v) in prior:close(vals[key],prior[Z.tag(v)][:len(b['ix'])])
    if k>=5:return len(vals)
    pos=b['pos'];ix=b['ix'];assert not set(pos)&set(tr)
    assert np.array_equal(pos,np.unique(np.r_[b['ca'],b['th'],ix]))
    models=bundle['models'];x,z=forecast.mats(pos)
    raw=fit.heads(models[0],x,z);bank={}
    for h in forecast.VARY:
        w=b['bank_'+h]
        close(w.sum(3),1.);assert w.shape==(NBOOT+1,NDRAW+1,len(pos),3)
        close(w[0,0],raw[h])
        raw[h+'_boot']=w[1:,0].mean(0);raw[h+'_flux']=w[0,1:].mean(0);raw[h+'_cross']=w[1:,1:].mean((0,1))
        u,fail,accepted,cover=risk.uncertainty_fold(b,h)
        close(sel[h+'_unc'][ix],u);close(sel[h+'_unsupported'][ix],fail)
        assert np.array_equal(sel[h+'_accept'][:,:,ix],accepted)
        assert np.array_equal(sel[h+'_set'][:,ix],cover)
        j=b['keys'].tolist().index(h+'_cross')
        close(b[h+'_unc'],forecast.variation(w,b['terms'][j],b['cutoffs'][j]))
    # Replay all bootstrap models on nominal parents and a spread of perturbed examples.
    for i,model in enumerate(models):
        v=fit.heads(model,x,z,False)
        for h in forecast.VARY:close(v[h],b['bank_'+h][i,0])
    for j,mode in enumerate(MC):
        m=read(L/(mode+'.npz'));assert np.array_equal(m['ok'][pos],b['mc_ok'][j])
        take=np.arange(j,len(pos),71);valid=m['ok'][pos[take]]
        a,z0=forecast.sample(m,pos[take])
        for i,model in enumerate(models):
            v=fit.heads(model,np.where(valid[:,None],a,x[take]),np.where(valid[:,None],z0,z[take]),False)
            for h in forecast.VARY:close(v[h],b['bank_'+h][i,j+1,take])
    with np.load(A/'scores'/f'pool{k:02}.npz') as orig:
        for key in ['peak','observer']:raw[key]=orig[CONTROLS[key]][np.searchsorted(orig['pos'],pos),:3]
    for j,key in enumerate(b['keys']):
        base=key.removesuffix('_partial');mode='legacy' if key==base else 'partial'
        cf=forecast.calibrate(raw[base][b['cal_pos']],s,mode)
        close(cf,b['terms'][j])
        p=forecast.apply(raw[base],cf,mode,K.cell[pos],K.binary[pos])
        z=p[np.searchsorted(pos,b['th']),2]
        rule=Z.operating(K.y[b['th']],z)
        assert rule['cut']==b['cutoffs'][j] and Z.feasible(K.y[b['th']],z>=rule['cut'])
        close(forecast.decide(p[b['ix_pos']],rule['cut']),vals[key])
    for mode in STRESS:
        with np.load(A/(mode+'_input.npz') if mode in STRESS[:2] else L/(mode+'.npz')) as w:ok=w['ok'][ix]
        for arr in b[mode]:
            assert np.array_equal(arr[:,3]>=0,ok) and np.isnan(arr[~ok,:3]).all()
            close(arr[ok,:3].sum(1),1.)
    return len(vals)
def run():
    if not __debug__:raise ValueError('Assertions required')
    for name in ['design','classifiers','measurement','models','policy','forecast','risk_policy','risk']:check(name)
    init()
    sel=read(R/'risk.npz');assert np.array_equal(sel['ids'],K.ids[:N])
    n=sum(checked_fold(k,sel) for k in range(42))
    print('Verified 42 partitions, 252 fitted bundles and',n,'forecast sets',flush=True)
    pred=report.join(0);p=read(R/'heldout.npz');assert np.array_equal(p.pop('ids'),K.ids[:N])
    assert set(pred)==set(p)
    scores=table('metrics').set_index(['group','key'])
    gates=table('gates').set_index(['group','key','metric'])
    roles=table('selective_risk')
    for name,v in p.items():
        close(pred[name],v)
        for group in ['combined','sparse']:
            j=K.group_masks()[group];y=K.y[j];a=v[j]
            z=report.detail(y,a)
            for c,val in z.items():close(float(scores.loc[(group,name),c]),float(val))
            close(average_precision_score(y==2,a[:,2]),z['AP'])
            assert z['coverage']==1 and z['TP']+z['miss_to_Ia']+z['miss_to_II']==z['Ibc']
            for c,ok in evaluate(z).items():
                g=gates.loc[(group,name,c)]
                assert g.passed==ok and g.threshold==GATES[c][0]
                close(g.value,z[c])
            if name.endswith('_cross'):
                x=roles[(roles.group==group)&(roles.key==name[:-6])&(roles.target==1)]
                assert len(x)==len(risk.RISK) and x.coverage.eq(1).all() and x.TP.eq(z['TP']).all()
    assert len(gates)==len(pred)*16 and gates.index.is_unique
    assert table('refits').query("group=='sparse'").groupby('key').rep.nunique().eq(25).all()
    sel=table('selection');assert len(sel)==len(pred)-1
    assert np.array_equal(sel.advance.values,sel[['complete','absolute','gain','noninferior','sources','transfer']].all(axis=1))
    inner=table('inner_draws')
    assert len(inner)==12000 and inner.groupby(['key','mode']).size().eq(1000).all()
    flags=read(R/'review_flags.npz');assert np.array_equal(flags.pop('ids'),K.ids[:N]) and len(flags)==38
    tally=table('review_flags')
    for _,row in tally.iterrows():
        method=row['method'];key=row['key'];target=int(100*row['target'])
        j=K.group_masks()[row['group']]
        flagged=flags[f'{key}__{method}__{target}']
        assert not np.any(flagged[p[key][:,3]==2])
        assert flagged[:,0].sum()==flagged[:,1].sum()
        close(flagged[j].sum(0),[row.flagged,row.score_flagged])
        close(flagged[j&(K.y==2)].sum(0),[row.flagged_ibc,row.score_ibc])
    assert not table('evidence').eligible_V11.any()
    print('Verified all review lists, equal volumes and 12000 inner resamples')
    print('Replayed all five outer folds, uncertainty sets and diagnostics,',len(gates),'gate values and 25 paired refits')
if __name__=='__main__':run()
