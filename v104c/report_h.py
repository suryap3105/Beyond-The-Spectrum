"""Historical gate results, transfer, missed-case accounting and paired controls."""
from common_h import *
from risk_h import summarize
from predict_h import VARY
import hashlib
PRIMARY=['bridge','bridge_cross']
SECOND=['flat','peak','cc_first','ii_first','direct','pairwise','conditional_cross']
def fetch(k):
    with np.load(F/f'fold{k:02}.npz') as b:
        assert b['stamp'].item()==B.sha(R/'policy_seal.json')
        return b['ix'],dict(zip(b['keys'],b['values']))
def join(start):
    n=MAIN if start==32 else N
    out={};seen=[]
    for k in range(start,start+5):
        ix,v=fetch(k);seen.extend(ix.tolist())
        for key,x in v.items():out.setdefault(key,np.full((n,4),np.nan))[ix]=x
    assert sorted(seen)==list(range(n)) and all(np.isfinite(a).all() for a in out.values())
    return out
def detail(y,p):
    s=metric(y,p)
    return {**s,**Q.precision(s),**Q.fixed_fpr(y,p),**H.bounds(y,p)}
def assessments(p):
    rows=[];decisions=[];byclass=[];y=K.y
    for cohort,j in K.group_masks().items():
        for key,v in p.items():
            s=detail(y[j],v[j]);ok=evaluate(s)
            rows.append(dict(group=cohort,key=key,**s))
            if cohort in ['combined','sparse']:
                for field,(threshold,direction) in GATES.items():
                    decisions.append(dict(group=cohort,key=key,metric=field,value=s[field],threshold=threshold,passed=ok[field]))
            for k,label in enumerate(B.CL):
                use=j&(y==k);w=v[use]
                byclass.append(dict(group=cohort,key=key,truth=label,n=sum(use),loss=-np.log(w[:,k].clip(1e-12)).mean(),
                    own=w[:,k].mean(),p_ibc=w[:,2].mean(),called_Ia=sum(w[:,3]==0),called_II=sum(w[:,3]==1),called_Ibc=sum(w[:,3]==2)))
    dump(rows,'metrics');dump(decisions,'gates');dump(byclass,'classes')
    cuts=pd.concat([pd.read_csv(F/f'fold{k:02}.csv') for k in range(42)],ignore_index=True)
    dump(cuts,'thresholds')
    out=[]
    for name,g in cuts.query('rep<5').groupby('key'):
        closed=g['cut']>1;idx=np.isin(K.h.fold.values,g.rep[closed]);sparse=idx&~K.q
        out.append(dict(key=name,closed=closed.sum(),precision_shortfall=sum(g.reason=='precision_shortfall'),
            no_true_in_budget=sum(g.reason=='no_true_in_budget'),disabled=idx.sum(),disabled_sparse=sparse.sum(),
            disabled_sparse_ibc=sum(sparse&(y==2))))
    dump(out,'feasibility')
    t=pd.DataFrame(rows)
    print(t[(t.group=='sparse')&t.key.isin([REF,*PRIMARY,*SECOND])][['key','TP','FP','AP','low','balanced','ECE','gates']].round(4).to_string(index=False),flush=True)
def missed(p):
    y=K.y;s=~K.q;truth=s&(y==2);ref=p[REF][:,3]
    old=read(A/'heldout.npz')
    assert np.array_equal(old.pop('ids'),K.ids[:N])
    for label,key in CONTROLS.items():np.testing.assert_allclose(p[label],old[Z.tag(key)],atol=1e-9,rtol=0)
    found=np.any([v[:,3]==2 for v in old.values()],axis=0)
    assert sum(truth&~found)==57 and sum(truth&(ref==0))==52 and sum(truth&(ref==0)&~found)==43
    records=[];res=[]
    b={key:v[:,3]==2 for key,v in p.items()};b['any_new']=np.any(list(b.values()),axis=0)
    for key,c in b.items():
        rows=dict(key=key,TP=sum(c&truth),FP=sum(c&s&~truth),new_TP=sum(c&truth&(ref!=2)),
                  lost_TP=sum(~c&truth&(ref==2)),new_FP=sum(c&s&~truth&(ref!=2)),removed_FP=sum(~c&s&~truth&(ref==2)),
                  conditional_Ia=sum(c&truth&(ref==0)),conditional_II=sum(c&truth&(ref==1)),old_57=sum(c&truth&~found),
                  old_43=sum(c&truth&~found&(ref==0)),unpaired_recovered=sum(c&truth&(K.cell[:N]==0)))
        records.append(rows)
        for g,mask in [('Ia52',truth&(ref==0)),('all57',truth&~found),('common43',truth&~found&(ref==0))]:
            if key=='any_new':continue
            pr=p[key][mask,2];neg=p[key][s&~truth,2]
            nfp=np.array([sum(neg>=z) for z in pr])
            res.append(dict(key=key,group=g,n=sum(mask),TP=sum(c&mask),within_1=sum(nfp<=14),within_2=sum(nfp<=28),
                       within_4=sum(nfp<=56),median_false_if_called=np.median(nfp),median_p=np.median(pr)))
    dump(records,'recoveries');dump(res,'missed_rank')
def performance():
    fields=['AP','low','recall','FPR','balanced','loss','ECE']
    groups=K.group_masks();y=K.y;refits=[];transfer=[]
    for k in range(5,30):
        ix,p=fetch(k)
        for group in ['combined','sparse','sparse_main','sparse_added']:
            j=groups[group][ix];t=y[ix][j]
            if not (t==2).any():continue
            base=metric(t,p[REF][j])
            for name,v in p.items():
                if name==REF:continue
                m=metric(t,v[j])
                refits.append(dict(rep=k-5,key=name,group=group,**{f:m[f]-base[f] for f in fields}))
    dump(refits,'refits')
    for start,name in [(30,'time'),(31,'field0'),(32,'all_fields'),(37,'sky_sectors')]:
        if start<32:ix,p=fetch(start)
        else:p=join(start);ix=np.arange(MAIN if start==32 else N)
        for group in ['combined','sparse']:
            j=groups[group][ix];t=y[ix][j]
            for key,v in p.items():
                transfer.append(dict(test=name,group=group,key=key,**detail(t,v[j])))
    dump(transfer,'transfer')
def stress():
    # Every external identity contributes once. It has no role in model fitting or decision selection.
    hf=np.array([int(hashlib.sha256(('103c|'+oid).encode()).hexdigest()[:8],16)%5 for oid in K.a.index])
    assert not K.df(D/'external_labels.csv').reindex(K.a.index).truth.eq('Ibc').any()
    sparse=K.a["sparse"].eq(True).values
    out={};scenes={m:{} for m in STRESS}
    for k in range(5):
        with np.load(F/f'fold{k:02}.npz') as b:
            ix=b['ix'];keys=b['scenario_keys'];j=hf==k
            for key,v in zip(keys,b['outside']):
                out.setdefault(key,np.full((len(sparse),4),np.nan))[j]=v[j]
            for mode in STRESS:
                for key,v in zip(keys,b[mode]):scenes[mode].setdefault(key,np.full((N,4),np.nan))[ix]=v
    rows=[];checks=[];ledger=[]
    for name,v in out.items():
        assert np.isfinite(v).all()
        for label,j in [('combined',np.ones(len(v),bool)),('sparse',sparse),('well',~sparse)]:
            fp=sum(v[j,3]==2)
            lo,hi=Q.interval(fp,sum(j),.05)
            checks.append(dict(key=name,group=label,n=sum(j),FP=fp,FPR=fp/sum(j),lower=lo,upper=hi))
    dump(checks,'external_fp')
    for mode in STRESS+MC:
        with np.load(A/(mode+'_input.npz') if mode in STRESS[:2] else L/(mode+'.npz')) as data:
            ok=data['ok'];changed=(data['group']!=K.cell[:N])&ok
            original=K.features['gr_peak'][:N,-1]
            color=data['gr_peak'][:,-1]
            for group,j in K.group_masks().items():
                supported=ok&j;valid=supported&np.isfinite(color)&np.isfinite(original)
                ledger.append(dict(scenario=mode,group=group,n=sum(j),supported=sum(supported),Ibc=sum((K.y==2)&j),
                    supported_Ibc=sum((K.y==2)&supported),changed_group=sum(changed&j),measured_pair=sum(supported&(data['group']!=0)),
                    color_lost=sum(np.isfinite(original)&~np.isfinite(color)&supported),both_color=sum(valid),
                    median_color_change=np.median(np.abs(original[valid]-color[valid])) if valid.any() else np.nan))
                if mode in MC or group not in ['sparse','combined','sparse_no_pair','short_paired','repeat_sparse','well']:continue
                for name,v in scenes[mode].items():
                    assert np.array_equal(v[:,3]>=0,ok) and np.isnan(v[~ok,:3]).all()
                    rows.append(dict(scenario=mode,key=name,group=group,**metric(K.y[j],v[j])))
    dump(rows,'stress');dump(ledger,'measurements')
def run():
    check('risk');check('forecast');init()
    p=join(0);write(R/'heldout.npz',ids=K.ids[:N],**p)
    assessments(p);missed(p);summarize(p)
    print('Primary diagnostics complete',flush=True)
    stress();performance()
    print('Finished stress tests, transfer checks, paired refits')
if __name__=='__main__':run()
