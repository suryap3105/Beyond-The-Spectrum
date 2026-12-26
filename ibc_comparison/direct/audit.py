"""Parent-level evaluation. Label join only after predictions have been made."""
from history import verify,HERE,ROOT,digest,BTS,pd,np,json
from extra import PEC
from guard import protect,apply
from auto_eval import wilson
from sklearn.metrics import roc_auc_score
from scipy.stats import binomtest
import sys,joblib
A=ROOT/'automatic'
T=HERE/'transfer'

def family(s):
    if s in ['SN Ib','SN Ic','SN Ic-BL','SN Ib/c']:return 'Ibc'
    if str(s).startswith('SN Ia'):return 'Ia'
    if str(s).startswith('SN II'):return 'II'
    return 'excluded'
def table(file):
    return pd.read_csv(file,index_col='parent',float_precision='round_trip')
def historical(era):
    if era=='development':
        d=table(A/'development_base.csv')
        panel=table(ROOT/'early/replay_base.csv').loc[d.index]
        f=table(ROOT/'extended/final.csv').loc[d.index]
        assert d.preserve.equals(f.old_cut&d.family.eq('Ibc')) and d.preserve.sum()==65
        d['historical']=f.old_cut
        d['queue_final']=f.queue_final
        rival=pd.read_parquet(A/'rival_scores.parquet').loc[d.index]
    else:
        d=table(A/f'external_{era}.csv').rename(columns={'type':'label'})
        panel=table(HERE/('votes2024.csv' if era=='assisted' else 'votes_blind.csv')).loc[d.index]
        frozen=table(A/f'forecast_{era}.csv').loc[d.index]
        for field in frozen:np.testing.assert_allclose(frozen[field],d[field],atol=1.e-8)
        if era!='blind':
            rival=joblib.load(A/'rival_2024.joblib').predict(pd.read_parquet(A/'fit_fixed.parquet').loc[d.index])
            for col in ['Ia','IIb']:np.testing.assert_allclose(rival[col],d['rolling_'+col])
    if era=='blind':q=protect(d,panel)
    else:
        s=pd.read_csv(HERE/'risk_scores.csv',index_col=0).loc[d.index]
        q=apply(d,panel,s,rival,json.loads((HERE/'calibration.json').read_text()))
        d=d.join(s.add_prefix('risk_'))
    return d.join(q.drop(columns=['automatic','previous']))

def transfer():
    stamp=json.loads((T/'predictions.json').read_text())
    assert all(digest(ROOT/path)==h for path,h in stamp['files'].items())
    assert all(digest(T/(arm+'.csv'))==h for arm,h in stamp['predictions'].items())
    info=pd.read_parquet(T/'info.parquet')
    # Never take the older project's broader Ibc label as truth.
    v=pd.read_csv(ROOT.parent/'v10/inputs/labels.csv',index_col='parent').loc[info.index]
    assert v.object_id.equals(info.oid)
    b=pd.read_csv(BTS,usecols=['ZTFID','IAUID','type'])
    b=b[b.ZTFID.isin(info.oid)].copy()
    b['parent']=b.IAUID.str[2:].str.lower()
    b=b.set_index('parent').reindex(info.index)
    assert b.ZTFID.eq(info.oid).all()
    assert b.IAUID.eq(v.IAUID).all()
    info['label']=b.type
    info['family']=info.label.map(family)
    info['archive_type']=v.type
    print('earlier archive vs BTS subtype mismatches',int((info.label.fillna('')!=v.type.fillna('')).sum()))
    info['epoch']=info.index.str[:4]
    pd.crosstab(info.epoch,info.family).to_csv(T/'taxonomy.csv')
    info.to_csv(T/'joined.csv')
    for arm in stamp['predictions']:
        q=table(T/(arm+'.csv'))
        assert q.index.equals(info.index)
        d=info.join(q)
        for year,group in d[d.family.ne('excluded')].groupby('epoch'):
            yield year,arm,group

def metrics(tag,arm,d,policy):
    k=d[policy]
    y=d.family.eq('Ibc')
    sparse=d.n.lt(14)
    ia=d.family.eq('Ia')
    pec=d.label.isin(PEC)
    iib=d.label.eq('SN IIb')
    assert pd.api.types.is_bool_dtype(k) and k.notna().all()
    tp=(y&k).sum()
    fp=(~y&k).sum()
    def ratio(a,b):return a/b if b else np.nan
    out=dict(period=tag,arm=arm,decision=policy,n=len(d),pos=y.sum(),tp=tp,fp=fp,fn=(y&~k).sum(),tn=(~y&~k).sum(),
            precision=ratio(tp,k.sum()),recall=ratio(tp,y.sum()),fpr=ratio(fp,(~y).sum()),f1=ratio(2*tp,y.sum()+k.sum()))
    for key,n,m in [('recall',tp,y.sum()),('precision',tp,k.sum()),('fpr',fp,(~y).sum())]:
        out[key+'_lo'],out[key+'_hi']=wilson(n,m)
    for key,mask in [('sparse',sparse&y),('dense',~sparse&y),('Ia',ia),('pec',pec),('Iax',d.label.eq('SN Iax')),
                     ('bg',d.label.eq('SN Ia-91bg')),('Ia_pec',d.label.eq('SN Ia-pec')),('Ia_91T',d.label.eq('SN Ia-91T')),
                     ('IIb',iib),('other_II',d.family.eq('II')&~iib)]:
        out[key]=(mask&k).sum()
        out[key+'_n']=mask.sum()
    assert out['Ia']+out['IIb']+out['other_II']==fp
    for base in ['historical','queue_final','panel','previous','automatic','protected','wide']:
        if base not in d:continue
        out['lost_'+base]=(y&d[base]&~k).sum()
        out['gained_'+base]=(y&~d[base]&k).sum()
        out['removed_fp_'+base]=(~y&d[base]&~k).sum()
        out['added_fp_'+base]=(~y&~d[base]&k).sum()
    return out

def run():
    verify()
    rows=[];details=[];separation=[];subgroups=[];losses=[]
    data=[('2021-23','assisted',historical('development'))]
    data.extend([('2024',arm,historical(arm)) for arm in ['assisted','blind'] if arm!='blind' or (HERE/'votes_blind.csv').exists()])
    if '--earlier' not in sys.argv:data.extend(transfer())
    for tag,arm,d in data:
        assert d.index.is_unique and d.oid.is_unique
        assert d.label.map(family).eq(d.family).all()
        assert (d.protected==(d.automatic|d.previous|d.panel)).all()
        assert (d.wide==(d.protected|d.panel_recovery)).all()
        if tag=='2021-23':
            assert d.loc[d.preserve,'protected'].all()
            assert d.loc[d.queue_final&d.family.eq('Ibc'),'automatic'].all()
        if arm=='assisted':
            # Secondary projections of the same saved warnings, after seeing 2024.
            d=d.copy()
            d['test_current']=d.automatic&~d.all_alert
            d['test_two']=d.two_versions&~d.all_alert
            d['test_wide']=d.wide&~d.all_alert
        for pol in ['historical','queue_final','panel','panel_recovery','previous','initial','screened','stable','automatic','recovery',
                    'two_versions','protected','wide','test_veto','test_caps','test_restore','test_wide_restore','test_combined',
                    'test_current','test_two','test_wide']:
            if pol not in d:continue
            rows.append(metrics(tag,arm,d,pol))
        y=d.family.eq('Ibc')
        m=d.n.lt(14)
        for name,mask in [('sparse',m),('dense',~m)]:
            t=d[y&mask]
            losses.append(dict(period=tag,arm=arm,density=name,n=len(t),initial=t.initial.sum(),
                 before_and_after=(~t.initial&~t.automatic).sum(),dropped=(t.initial&~t.automatic).sum(),
                 expanded=(~t.initial&t.automatic).sum(),automatic=t.automatic.sum(),protected=t.protected.sum(),wide=t.wide.sum()))
        for key,g in d.groupby('label'):
            subgroups.append(dict(period=tag,arm=arm,label=key,n=len(g),sparse=g.n.lt(14).sum(),
                                   **{k:g[k].sum() for k in ['panel','previous','automatic','protected','wide','test_caps','test_restore','test_veto'] if k in g}))
        if arm=='assisted':
            for label,classes in [('pec',PEC),('IIb',['SN IIb']),('Iax',['SN Iax']),('bg',['SN Ia-91bg']),('other_pec',PEC[2:])]:
                for category,subset in [('whole',d.n>0),('automatic',d.automatic),('protected',d.protected)]:
                    v=d[subset&(y|d.label.isin(classes))]
                    z=v.label.isin(classes)
                    risk=v['risk_'+label]
                    flag=v['risk_'+label+'_alert']
                    separation.append(dict(period=tag,subset=category,task=label,n_target=z.sum(),n_Ibc=(~z).sum(),
                                auc=roc_auc_score(z,risk) if z.nunique()==2 else np.nan,flagged_target=(flag&z).sum(),flagged_Ibc=(flag&~z).sum()))
        details.append(d.assign(period=tag,arm=arm))
    summary=pd.DataFrame(rows)
    details=pd.concat(details)
    assert not details[details.arm.eq('assisted')].index.duplicated().any()
    assert details[details.arm.eq('assisted')].oid.is_unique
    details.to_csv(HERE/'events.csv',index_label='parent')
    summary.to_csv(HERE/'metrics.csv',index=False)
    pd.DataFrame(separation).to_csv(HERE/'discrimination.csv',index=False)
    pd.DataFrame(subgroups).to_csv(HERE/'subtypes.csv',index=False)
    pd.DataFrame(losses).to_csv(HERE/'sparse.csv',index=False)
    keep=summary.decision.isin(['panel','previous','automatic','protected','wide','test_veto','test_caps','test_restore','test_combined'])
    print(summary[keep][['period','arm','decision','pos','tp','fp','sparse','sparse_n','Ia','pec','IIb','other_II','lost_panel','lost_automatic','lost_protected']].to_string(index=False))

if __name__=='__main__':run()

