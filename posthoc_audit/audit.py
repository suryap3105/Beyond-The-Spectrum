"""Exploratory post hoc tabulation only. No training, ranking decisions, G7 source labels, or V11."""
from pathlib import Path
from io import BytesIO
from statistics import NormalDist
from itertools import combinations
import hashlib,subprocess,json,math
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
D=HERE/'tables'
ROOT=HERE.parent
G='g7_round'; H='host_dev'; R='oanet_0.8'
REV={G:'556bb0375f4bad972a0001c1e909bcd54dbd796d',H:'48955fcf775ea5aed17530c85a623a603ad3de2b',R:'17afbbf3c1923a8e4c1b8f60453b5715fd3c1ad6'}
fit_rev='c6d40fa835f497289c7ad9a5ed5d2382faca495a'
auth={'release/blind/physical.parquet':'5d403119d97387a483c9aa58edd53e39bc2f91a0b1251bed6e5e4e895ea3da1f',
      'results/Ibc_screened.csv':'906187110697fddbfa0edd1ee617e551cfbf40d366c35685d63828d7b070b498'}
manifest=[]
def file(d,f,rev=None):
    target=ROOT/d/f
    rev=rev or REV[d]
    b=subprocess.check_output(['git','-C',str(ROOT/d),'show',rev+':'+f])
    chk=hashlib.sha256(b).hexdigest()
    local=hashlib.sha256(target.read_bytes()).hexdigest()
    assert local==chk and auth.get(f,chk)==chk
    manifest.append(dict(source=target.as_posix(),commit=rev,git_sha256=chk,local_sha256=local,match=True))
    return BytesIO(b)
def output(name,data):
    a=pd.DataFrame(data).copy()
    a.insert(0,'evidence','Exploratory post hoc')
    a.to_csv(D/(name+'.csv'),index=False,lineterminator='\n')
def wil(x,n):
    x,n=int(x),int(n)
    assert 0<=x<=n
    if n==0:return dict(x=x,n=n,rate=None,lo=None,hi=None)
    t=NormalDist().inv_cdf(.975)
    p=x/n;q=t*t/n
    c=(p+q/2)/(1+q);d=t*math.sqrt((p*(1-p)+q/4)/n)/(1+q)
    return dict(x=x,n=n,rate=p,lo=max(0,c-d),hi=min(1,c+d))
M=['salt_mae','arn_mae','plateau_mae','cool_mae','salt_loss','arn_loss','plateau_loss','cool_loss','arn_td','arn_mni','cool_width','cool_gain','arn_bias0','arn_bias1']
C='Confirmation'; L='G7'
names={C:['P0','published','nested'],L:['C2','P0','published']}
fits=['salt','arn','plateau','cool']
def load():
    s=pd.read_parquet(file(H,'confirmation/lock/scores.parquet'),columns='idx parent year source n status support admit P0 nested published'.split())
    m=pd.read_csv(file(H,'confirmation/lock/queues.csv'),float_precision='round_trip')
    o=pd.read_csv(file(H,'confirmation/outcomes/labels.csv'),usecols=['parent','oid','idx','label','kind'])
    t=s.merge(o,on=['idx','parent'],validate='1:1')
    assert len(t)==len(s)==len(o)==2029 and t.parent.is_unique
    filt=[('parent','in',t.parent.tolist())]
    info=pd.read_parquet(file(G,'inputs/parents.parquet'),columns=['parent','oid','bands','n','admit','status','pipeline'],filters=filt).loc[t.parent]
    for v in ['n','oid','status','admit']:assert (t[v].to_numpy()==info[v].to_numpy()).all()
    assert (t.source.to_numpy()==info.pipeline.to_numpy()).all()
    t['bands']=info.bands.to_numpy()
    x=pd.read_parquet(file(G,'inputs/physical.parquet'),columns=['parent']+M,filters=filt)
    assert x.index.is_unique and set(x.index)==set(t.parent)
    t=t.join(x,on='parent',validate='1:1').set_index('oid',verify_integrity=True)
    t['Ibc']=t.kind.eq(1)
    t['period']=t.year.astype(str).replace({'2026':'2026 H1'})
    t['pipeline']=t.source
    t['cohort']=C
    for j in names[C]:
        for k in (10,25,50):
            u=m[m.arm.eq(j)&m.k.eq(k)]
            assert u.idx.is_unique and len(u)=={10:25,25:62,50:125}[k]
            assert np.allclose(t.set_index('idx').loc[u.idx,j],u.score,rtol=0,atol=1e-14)
            t[j+'_sel'+str(k)]=t.idx.isin(u.idx)
    u=pd.read_parquet(file(G,'release/queues/all.parquet'),columns=['oid','idx','peak_year','source','n','bands','status','admit']+
          [a+b for a in ['C2','P0prime','published'] for b in ('','_rank_end','_selected')])
    y=pd.read_parquet(file(G,'release/outcomes/joined.parquet'),columns=['oid','family','type']+list(u.columns))
    pd.testing.assert_frame_equal(y[list(u.columns)],u)
    assert len(y)==956 and y.index.is_unique and t.index.intersection(y.index).empty
    g=y.rename(columns={'type':'label','peak_year':'year','P0prime':'P0','P0prime_rank_end':'P0_rank_end','P0prime_selected':'P0_selected'}).copy()
    g['Ibc']=g.family.eq('Ibc')
    g['period']='Pooled 2024–25';g['pipeline']='0.8 / '+g.source;g['cohort']=L
    for j in names[L]:g[j+'_sel29']=g[j+'_selected']
    z=pd.read_parquet(file(G,'release/blind/physical.parquet',fit_rev),columns=['oid']+M)
    assert z.index.is_unique and g.index.equals(z.index)
    g=g.join(z,validate='1:1')
    assert g.Ibc.sum()==37 and t.Ibc.sum()==109
    reg=pd.read_csv(file(R,'results/Ibc_screened.csv'),usecols=['oid','parent','registry_screen','model_screen','near_record'])
    assert reg.oid.is_unique and reg.parent.is_unique
    reg=reg.set_index('oid')
    assert not set(reg.loc[reg.index.isin(g.index),'parent'])&set(t.parent)
    assert not reg[reg.parent.isin(t.parent)&~reg.index.isin(t.index)].shape[0]
    for a in [t,g]:
        assert a.index.str.lower().is_unique and a.Ibc.equals(a.label.isin(['SN Ib','SN Ib/c','SN Ic','SN Ic-BL']))
        assert (a.status.eq('fit')==a.arn_mae.notna()).all()
        a['exposure']='not_applicable'
        b=a.index[a.Ibc]
        r=reg.reindex(b)
        assert r[['model_screen','near_record','registry_screen']].isna().all(axis=1).equals(~pd.Series(b.isin(reg.index),index=b))
        a.loc[b,'exposure']=np.select([r.registry_screen.isna(),r.model_screen.eq(True)|r.near_record.eq(True),r.registry_screen.eq(True)],
                          ['unknown','prior_role_or_near','registry_only'],default='screen_negative')
        a['count_bin']=pd.cut(a.n,[0,6,13,24,np.inf],labels=['1–6','7–13','14–24','25+']).astype(str)
        a['density']=np.where(a.n.lt(14),'sparse','non-sparse')
        for f in fits:
            v=a[f+'_mae']
            a[f+'_bin']=np.select([v.isna(),v.lt(.05),v.lt(.1)],['no fit','<5%','5–<10%'],default='10%+')
        a['fit_status']=a.status
    assert not set(g.index.str.lower())&set(t.index.str.lower())
    assert g.exposure.eq('registry_only').sum()==28
    assert g.exposure.eq('screen_negative').sum()==9
    return t,g
def priority(q,models,k):
    """All selected flags are copied. Ranks describe the originals only."""
    a=q.copy()
    limit={10:{2024:10,2025:10,2026:5},25:{2024:25,2025:25,2026:12},50:{2024:50,2025:50,2026:25}}
    a['capacity']=29 if k==29 else a.year.map(limit[k])
    a['budget']='primary' if k in [25,29] else 'secondary_'+str(k)
    for j in models:
        flag=j+'_selected'
        a[flag]=a[j+'_sel'+str(k)]
        assert (a.loc[a[flag],'admit']&a.loc[a[flag],j].notna()).all()
        pos=a.groupby('period')[j].rank(ascending=False,method='max')
        if k==29:
            pd.testing.assert_series_equal(pos,a[j+'_rank_end'],check_names=False)
        a[j+'_rank']=pos
        a[j+'_gap']=pos-a.capacity
        a[j+'_cut']=a.period.map(a[a[flag]].groupby('period')[j].min())
        a[j+'_margin']=a[j]-a[j+'_cut']
        assert a[flag].equals(pos.le(a.capacity))
        assert a.groupby('period')[flag].sum().eq(a.groupby('period').capacity.first()).all()
        assert a.loc[~a.admit,j].isna().all()
        a[j+'_reason']=np.select([a[flag],~a.admit,a[j].isna()],['selected','not admitted','no eligible score'],default='below capacity')
    a['chosen_by']=a[[j+'_selected' for j in models]].apply(lambda r:' | '.join(j for j in models if r[j+'_selected']),axis=1)
    a['selected_count']=sum(a[j+'_selected'].astype(int) for j in models)
    return a
def view(a):
    keys=['cohort','period','year','budget','capacity','oid','parent','label','pipeline','n','bands','density','fit_status','admit','chosen_by','selected_count']
    keys+=[j+x for j in ['C2','P0','published','nested'] for x in ('','_selected','_rank','_gap','_cut','_margin','_reason')]
    return a.reset_index().reindex(columns=keys+M)
def gapband(d):
    return np.select([d.le(5),d.le(10),d.le(25),d.le(50),d.le(100)],['1–5','6–10','11–25','26–50','51–100'],default='101+')
def audit():
    t,g=load()
    base=[priority(t,names[C],25),priority(g,names[L],29)]
    extras=[priority(t,names[C],k) for k in (10,50)]
    output('source_hashes',manifest)
    output('ibc_parents',pd.concat([view(a[a.Ibc]) for a in base],ignore_index=True))
    rows=[];fitrows=[];lost=[];diff=[];only=[];inter=[];ctrl=[];review=[];ii=[];iic=[];missing=[];expo=[];bounds=[]
    for a in base+extras:
        co=a.cohort.iloc[0];budget=a.budget.iloc[0];models=names[co]
        for u,v in combinations(models,2):
            for j,k in [(u,v),(v,u)]:
                b=a[j+'_selected']&~a[k+'_selected']
                diff.append(view(a[b].sort_values(['period',j+'_rank'])).assign(in_only=j,versus=k))
                if budget=='primary':
                    inter.append(dict(cohort=co,in_only=j,versus=k,**wil(a.loc[b,'Ibc'].sum(),b.sum())))
        only.append(view(a[a.selected_count.eq(1)]))
        ii.append(view(a[a.label.eq('SN IIb')&a.selected_count.gt(0)]))
        for j in models:
            selected=a[j+'_selected']
            ref=a[selected&a.Ibc]
            for key,r in a[selected&a.label.eq('SN IIb')].iterrows():
                row=dict(cohort=co,period=r.period,budget=budget,arm=j,oid=key,score=r[j],rank=r[j+'_rank'])
                for tag,z in [('Ibc',ref),('Ib',ref[ref.label.eq('SN Ib')])]:
                    for name in ['n','bands',j]+M:
                        x=z[name].dropna()
                        val=r[name]
                        q1,med,q3=x.quantile([.25,.5,.75]).tolist()
                        cmp='unavailable' if not len(x) or pd.isna(val) else 'below' if val<q1 else 'above' if val>q3 else 'inside'
                        iic.append(dict(**row,ref=tag,feature='score' if name==j else name,value=val,reference_n=len(x),q1=q1,median=med,q3=q3,relation_to_middle_half=cmp))
            if budget!='primary':continue
            for typ,mask in [('Ibc just below',a.Ibc&~selected&a[j].notna()),('selected control',~a.Ibc&selected)]:
                b=a[mask].copy()
                num=b.groupby('period')[j].rank(ascending=False,method='min')
                rev=view(b).assign(arm=j,review_reason=typ,priority=num.to_numpy(),first_five=num.le(5).to_numpy(),score=b[j].to_numpy(),rank=b[j+'_rank'].to_numpy(),gap=b[j+'_gap'].to_numpy())
                review.append(rev.sort_values(['period','priority','oid']))
            missing.append(view(a[a.Ibc&a[j].isna()]).assign(arm=j))
    output('pairwise_unique',pd.concat(diff,ignore_index=True))
    output('exclusive_to_one',pd.concat(only,ignore_index=True))
    output('pairwise_inventory',inter)
    output('iib_objects',pd.concat(ii,ignore_index=True))
    output('iib_against_selected',iic)
    review=pd.concat(review,ignore_index=True)
    cols=['cohort','period','arm','review_reason','priority','first_five','oid','parent','label','score','rank','gap']
    review=review[cols+[v for v in review if v not in cols]]
    output('review_ranked',review)
    output('review_first_five',review[review.first_five])
    output('review_unrankable',pd.concat(missing,ignore_index=True))
    output('registry_parents',pd.concat([a.loc[a.Ibc,['cohort','year','exposure']+[j+'_selected' for j in names[a.cohort.iloc[0]]]].reset_index() for a in base],ignore_index=True))
    for a in base:
        co=a.cohort.iloc[0]
        for j in names[co]:
            selected=a[j+'_selected']
            ib=a[a.Ibc]
            def hits(mask):
                return int(ib.loc[mask,j+'_selected'].sum()),int(mask.sum())
            U,V=hits(ib.exposure.eq('unknown'))
            for nm in ['registry_only','other_covered','screen_negative','prior_role_or_near','unknown']:
                mask=ib.exposure.eq(nm) if nm!='other_covered' else ib.exposure.isin(['prior_role_or_near','screen_negative'])
                x,n=hits(mask)
                expo.append(dict(cohort=co,model=j,exposure=nm,**wil(x,n)))
                if nm in ['registry_only','other_covered'] and V:
                    bounds.append(dict(cohort=co,model=j,exposure=nm,observed_n=n,observed_hits=x,unrecorded_n=V,
                       unrecorded_hits=U,minimum=x/(n+V-U),maximum=(x+U)/(n+U)))
    output('registry_recall',expo);output('registry_bounds',bounds)
    pool=pd.concat(base,axis=0,verify_integrity=True)
    for label,a in [(C,base[0]),(L,base[1]),('Pooled',pool)]:
        for j in (names[label] if label!='Pooled' else ['P0','published'])+['missed_by_all','missed_by_at_least_one']:
            b=a[a.Ibc].copy()
            if j=='missed_by_all':b['lost']=b.selected_count.eq(0)
            elif j=='missed_by_at_least_one':b['lost']=b.selected_count.lt(3)
            else:
                b['lost']=~b[j+'_selected'].astype(bool)
                z=b[b.lost].copy()
                z['distance']=np.where(z[j+'_reason'].eq('below capacity'),gapband(z[j+'_gap']),z[j+'_reason'])
                lost.append(view(z).assign(summary_scope=label,arm=j,miss=z[j+'_reason'].to_numpy(),distance=z.distance.to_numpy()))
                for nm in ['not admitted','no eligible score','1–5','6–10','11–25','26–50','51–100','101+']:
                    rows.append(dict(cohort=label,model=j,dimension='distance',group=nm,denominator='all misses',**wil(z.distance.eq(nm).sum(),len(z))))
                finite=z[z[j].notna()]
                for nm in ['1–5','6–10','11–25','26–50','51–100','101+']:
                    rows.append(dict(cohort=label,model=j,dimension='distance',group=nm,denominator='rankable misses',**wil(finite.distance.eq(nm).sum(),len(finite))))
                for key in ['not admitted','no eligible score','below capacity']:
                    rows.append(dict(cohort=label,model=j,dimension='stage',group=key,denominator='all misses',**wil(z[j+'_reason'].eq(key).sum(),len(z))))
            rows.append(dict(cohort=label,model=j,dimension='total',group='all',denominator='eligible Ibc',**wil(b.lost.sum(),len(b))))
            for key in ['label','count_bin','density','bands','fit_status','pipeline']+[m+'_bin' for m in fits]:
                for nm,z in b.groupby(key,dropna=False,observed=True):
                    for denom,n in [('Ibc in group',len(z)),('all misses',int(b.lost.sum()))]:
                        rows.append(dict(cohort=label,model=j,dimension=key,group=nm,denominator=denom,**wil(z.lost.sum(),n)))
            for nm,v in b.groupby('lost'):
                for metric in ['n']+M:
                    x=v[metric].dropna()
                    q1,med,q3=x.quantile([.25,.5,.75])
                    fitrows.append(dict(cohort=label,model=j,miss_definition_met=bool(nm),variable=metric,n=len(x),total=len(v),q1=q1,median=med,q3=q3))
    output('taxonomy',rows);output('fit_distributions',fitrows)
    miss=pd.concat(lost,ignore_index=True)
    output('missed_ibc',miss[miss.summary_scope!='Pooled'])
    output('all_models_missed',view(pool[pool.Ibc&pool.selected_count.eq(0)]))
    print('Exploratory post hoc. No inference. Counts of missed Ibc')
    print(pd.DataFrame(rows).query("dimension=='total'")[['cohort','model','x','n','rate','lo','hi']].round(4).to_string(index=False))
    print(pd.DataFrame(expo).round(3).to_string(index=False))
    print('IIb distinct',pd.concat(ii).groupby(['cohort','budget']).oid.nunique().to_dict())
    print('Review entries',len(review),'shortlist IDs',review[review.first_five].oid.nunique())
if __name__=='__main__':audit()
