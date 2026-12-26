"""Exploratory outcome joins only after host queues are locked."""
from host_exploration.queues import *
from confirmation.analyze import test,bounds,ratio,env,wil
from base import save
def boot(row,metric,value,interval=None):
    l,h=bounds(value) if interval is None else interval
    row[metric]=value[0];row[metric+'_lo']=l;row[metric+'_hi']=h
    row[metric+'_valid']=int(np.isfinite(value[1:]).sum())
def describe(f,q,types,scopes):
    summary=[]
    for s,mask in scopes.items():
        for i,name in enumerate(['other_Ia','Ibc','IIb','peculiar_Ia','other_II','all','controls']):
            cond=mask&((types==i) if i<5 else ((types!=1) if i==6 else True))
            n=int(cond.sum())
            row=dict(scope=s,class_name=name,n=n)
            for label,x in dict(associated=f.associated,ambiguous=f.status.eq('ambiguous'),unresolved=f.status.eq('unresolved_size'),
                        apparent_hostless=f.status.eq('apparent_hostless'),unsupported=~f.field_supported,photo_available=f.photo_z.notna(),
                        photo_used=f.method.eq('PS1_STRM'),pre_event_spec=f.method.eq('SDSS_dated'),distance=f.redshift.notna(),
                        valid_gr=f.gr.notna(),luminosity=f.luminosity.notna(),east=f.east,west=f.west,supported=q.support,
                        admitted=q.admit,rankable=q.P0.notna()).items():
                value=int((x&cond).sum())
                row[label]=value;row[label+'_fraction']=value/n if n else np.nan
                row[label+'_lo'],row[label+'_hi']=wil(value,n)
            summary.append(row)
    return pd.DataFrame(summary)
def joined(mask,ix,ref,yes):
    # Every bootstrap copy in an equal-score block is kept or omitted together.
    shared=[]
    for i in range(0,len(ix),256):
        z=ix[i:i+256];v=ref[i:i+256]
        r=np.arange(len(z))[:,None]
        sel=np.zeros((len(z),len(yes)+1),bool)
        sel[r,v]=True
        shared.append(sel[r,z]&(z>=0))
    a=np.vstack(shared)&mask[ix]
    return a.sum(1),(a&yes[ix]).sum(1)
def main():
    cfg,q,f=check_features()
    verify(E/'lock')
    tr=pd.read_csv(C/'outcomes/labels.csv')
    assert tr.parent.equals(q.parent) and tr.idx.equals(q.idx)
    types=tr.kind.to_numpy()
    assert set(types)==set(range(5))
    yes=types==1
    old=np.load(C/'lock/memberships.npz')
    add=np.load(E/'lock/memberships.npz')
    sample=old['sample']
    arms=['P0','SP','nested','published','combined','H3','SPcuts','H1','H2']
    picks={(a,k):(add if a in cfg['arms'] else old)[a+'_'+str(k)] for a in arms for k in K}
    masks={'pooled':np.ones(len(q),bool)}
    for y in YRS:masks[str(y)]=(q.year==y).to_numpy()
    for v in sorted(q.source.unique()):masks['pipeline '+v]=q.source.eq(v).to_numpy()
    masks.update(sparse=q['sparse'].to_numpy(),non_sparse=~q['sparse'].to_numpy(),hosted=f.associated.to_numpy(),
       unassociated=~f.associated.to_numpy(),apparent_hostless=f.status.eq('apparent_hostless').to_numpy(),
       distance=f.redshift.notna().to_numpy(),no_distance=f.redshift.isna().to_numpy(),
       SDSS_dated=f.method.eq('SDSS_dated').to_numpy(),PS1_STRM=f.method.eq('PS1_STRM').to_numpy())
    coverage=describe(f,q,types,masks)
    rows=[];pairs=[];swaps=[];tests={}
    for s,flag in masks.items():
        n=flag[sample].sum(axis=1);pos=(flag&yes)[sample].sum(axis=1)
        base=ratio(pos,n)
        for k in K:
            val={}
            for a in arms:
                ix=picks[a,k]
                use=(ix>=0)&flag[ix]
                rev=use.sum(1);cls=types[ix];tp=(use&(cls==1)).sum(1)
                prec=ratio(tp,rev)
                v=dict(tp=tp,fp=rev-tp,reviews=rev,precision=prec,recall=ratio(tp,pos),enrichment=ratio(prec,base))
                for num,tag in [(0,'other_Ia'),(2,'IIb'),(3,'peculiar_Ia'),(4,'other_II'),(-1,'unknown')]:v[tag]=(use&(cls==num)).sum(1)
                v['Ia']=v['other_Ia']+v['peculiar_Ia']
                assert np.array_equal(v['fp'],v['Ia']+v['IIb']+v['other_II'])
                rec=dict(scope=s,n=n[0],ibc=pos[0],arm=a,k=k)
                limits=dict(precision=wil(tp[0],rev[0]),recall=wil(tp[0],pos[0]),enrichment=env(tp[0],rev[0],pos[0],n[0]))
                for m,x in v.items():boot(rec,m,x,limits.get(m))
                val[a]=v;rows.append(rec)
            for a in cfg['arms']:
                for ref in ['P0','SP','nested','published']:
                    pair=dict(scope=s,n=n[0],ibc=pos[0],k=k,arm=a,ref=ref)
                    for m,x in val[a].items():boot(pair,m,x-val[ref][m])
                    pairs.append(pair)
                same,kept=joined(flag,picks[a,k],picks['P0',k],yes)
                swap=dict(scope=s,n=n[0],ibc=pos[0],k=k,arm=a)
                for m,x in dict(shared=same,same_ibc=kept,added=val[a]['tp']-kept,lost=val['P0']['tp']-kept,
                    jaccard=ratio(same,val[a]['reviews']+val['P0']['reviews']-same)).items():boot(swap,m,x)
                assert (val[a]['tp']>=kept).all() and (val['P0']['tp']>=kept).all()
                swaps.append(swap)
            if s=='pooled' and k==25:
                tests={a:test(val[a]['tp']-val['P0']['tp'],3) for a in cfg['holm_family']}
                prev=0
                for i,a in enumerate(sorted(tests,key=lambda a:tests[a]['p'] if tests[a]['p'] is not None else 1)):
                    p=tests[a]['p']
                    if p is None:continue
                    prev=max(prev,min(1,(3-i)*p))
                    tests[a]['holm']=prev
                old_h3=read(C/'results/testing.json')['c']['tests']['H3']
                assert all(tests['H3'][z]==old_h3[z] for z in ['p','delta','lower','upper'])
    metrics=pd.DataFrame(rows)
    oldq=pd.read_csv(C/'results/queues.csv')
    ix=['scope','k','arm']
    orig=oldq.set_index(ix)
    chk=metrics.set_index(ix).loc[orig.index,orig.columns]
    np.testing.assert_allclose(chk.to_numpy(float),orig.to_numpy(float),atol=1e-10,equal_nan=True)
    members=pd.read_csv(E/'lock/queues.csv').merge(tr[['idx','label','kind','parent']],on='idx',validate='m:1')
    out=E/'results';out.mkdir()
    for n,z in [('coverage',coverage),('metrics',metrics),('paired',pd.DataFrame(pairs)),('changes',pd.DataFrame(swaps)),('members',members)]:write(out/(n+'.csv'),z)
    save(out/'holm.json',dict(confirmatory=False,reason='Outcomes previously exposed and original test B inconclusive',tests=tests))
    seal(out,exploration=REV,explore_config=CFG,prior_metric_rows_verified=len(chk),n=len(q),ibc=int(yes.sum()),draws=len(sample)-1)
    print(tests)
    print(metrics.query('scope=="pooled" & k==25')[['arm','reviews','tp','tp_lo','tp_hi','enrichment','enrichment_lo','enrichment_hi','IIb','peculiar_Ia','other_Ia','other_II']].to_string(index=False))
if __name__=='__main__':main()
