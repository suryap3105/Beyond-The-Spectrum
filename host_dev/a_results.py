"""Paired parent uncertainty, no re-training. Rebuild queues for every draw."""
from ab import *
from sklearn.metrics import roc_auc_score,average_precision_score
from itertools import chain
SEED=1472026
B=2000
K=(10,25,50)
def stats(data):
    valid=data[np.isfinite(data)]
    if not len(valid):return [np.nan,np.nan,0]
    lo,hi=np.quantile(valid,[.025,.975])
    return [lo,hi,len(valid)]
def ratio(x,y):
    return np.divide(x,y,out=np.full(np.shape(x),np.nan),where=y!=0)
def ranks(y,s):
    order=np.argsort(-s,kind='stable')
    last=np.r_[np.flatnonzero(np.diff(s[order])!=0),len(s)-1]
    z=y[order]
    p=np.cumsum(z)[last];q=last+1-p
    pos=np.diff(np.r_[0,p]);neg=np.diff(np.r_[0,q])
    return (np.sum(pos*(q[-1]-q+neg*.5))/(p[-1]*q[-1]),np.sum(pos*p/(last+1))/p[-1])
def evaluate(name,frame,score,year,truth,indicators,stored=None):
    rng=np.random.default_rng(SEED)
    seasons=np.unique(year[frame])
    blocks=[frame[year[frame]==i] for i in seasons]
    boot=[np.vstack([x,rng.choice(x,(B,len(x)),replace=True)]) for x in blocks]
    total=np.concatenate(boot,axis=1)
    assert np.array_equal(np.sort(total[0]),frame)
    yes=truth==1
    operational=name=='frozen_gate'
    masks={'all':np.ones(len(year),bool)}
    if operational:masks.update({str(yr):year==yr for yr in seasons},**indicators)
    rows=[];perf=[];lists=[];rank_draw={}
    paired={}
    for arm,s in score.items():
        ss=np.where(np.isfinite(s),s,-1.e6)
        obs=np.array([ranks(yes[ii],ss[ii]) for ii in total])
        assert np.allclose(obs[0],[roc_auc_score(yes[frame],ss[frame]),average_precision_score(yes[frame],ss[frame])])
        rank_draw[arm]=obs
        for j,metric in enumerate(['AUC','AP']):
            perf.append([name,arm,len(frame),int(yes[frame].sum()),metric,obs[0,j],*stats(obs[1:,j])])
        byseason=[]
        for sample in boot:
            # Sort the sampled occurrences, then discard an entire boundary tie if it straddles K.
            best=np.take_along_axis(sample,np.argsort(-ss[sample],axis=1,kind='stable')[:,:51],axis=1)
            byseason.append(best)
        for k in K:
            parts=[]
            for best in byseason:
                lead=best[:,:k]
                keep=np.isfinite(s[lead])
                if best.shape[1]>k:
                    keep&=ss[lead]>ss[best[:,k,None]]
                parts.append(np.where(keep,lead,-1))
            sel=np.concatenate(parts,axis=1)
            chosen=sel[0][sel[0]>=0]
            assert np.unique(chosen).size==len(chosen)
            if operational and arm=='P0':
                assert set(chosen)==set(frame[stored['P0prime_K'+str(k)].to_numpy()])
            lists.extend([name,arm,k,int(i),int(year[i]),float(s[i]),int(truth[i])] for i in chosen)
            for split,flag in masks.items():
                eligible=flag[total];n=eligible.sum(1);p=(eligible&yes[total]).sum(1)
                used=(sel>=0)&flag[sel];take=used.sum(1)
                tp=(used&yes[sel]).sum(1)
                fp=take-tp
                prec=ratio(tp,take)
                recall=ratio(tp,p)
                dt=dict(reviews=take,tp=tp,fp=fp,precision=prec,recall=recall,enrichment=ratio(prec,ratio(p,n)))
                for j,label in enumerate(['other_Ia','Ibc','IIb','peculiar_Ia','other_II']):
                    if j!=1:dt[label]=(used&(truth[sel]==j)).sum(1)
                if split=='all':dt['per_season']=tp/len(blocks)
                key=k,split
                paired.setdefault(key,{})[arm]=dt
                for label,arr in dt.items():
                    lim=stats(arr[1:])
                    method='percentile'
                    if label in ['precision','recall']:
                        denom=take[0] if label=='precision' else p[0]
                        lim=[*wil(tp[0],denom)[1:],0]
                        method='Wilson'
                    rows.append([name,arm,k,split,n[0],p[0],take[0],label,arr[0],*lim,method])
    for (k,split),data in paired.items():
        mask=masks[split][frame]
        for label,v in data['SP'].items():
            dif=v.astype(float)-data['P0'][label]
            rows.append([name,'SP-P0',k,split,mask.sum(),yes[frame][mask].sum(),np.nan,label,dif[0],*stats(dif[1:]),'paired'])
    for j,metric in enumerate(['AUC','AP']):
        x=rank_draw['SP'][:,j]-rank_draw['P0'][:,j]
        perf.append([name,'SP-P0',len(frame),int(yes[frame].sum()),metric,x[0],*stats(x[1:])])
    return rows,perf,lists,rank_draw,paired
def run():
    a,h=before('a_results.py')
    for folder in ['a_spp','a_cv','a_input','a_svi']:confirmed(folder)
    verify(D/'prelabel')
    host=pd.read_parquet(D/'prelabel/associations.parquet',columns=['idx','associated','status'])
    assert host.idx.equals(a.idx)
    labels=families(a).to_numpy()
    chrono=pd.read_csv(D/'a_cv/frozen.csv',float_precision='round_trip')
    assert np.array_equal(chrono.manifest_row,a.manifest_row[924:])
    sp=pd.read_csv(D/'a_spp/chronological.csv',float_precision='round_trip')
    assert np.array_equal(sp.idx,a.idx[924:])
    folds=pd.read_csv(D/'a_spp/cv.csv',float_precision='round_trip')
    cuts=pd.read_csv(D/'a_spp/cut_audit.csv')
    masks={'sparse':a['sparse'].to_numpy(),'other_cadence':(~a['sparse']).to_numpy(),'associated':host.associated.to_numpy(),
          'unassociated':(~host.associated).to_numpy(),'apparent_hostless':host.status.eq('apparent_hostless').to_numpy()}
    p0=np.full(len(a),np.nan);p0[924:]=chrono.P0prime_raw
    spp=np.full(len(a),np.nan);spp[924:]=sp.SP
    gate=np.r_[np.zeros(924,bool),chrono.admit.to_numpy()]
    yr=a.year.to_numpy()
    validation=np.arange(924,3688)
    frames={'frozen_gate':(validation,{'P0':np.where(gate,p0,np.nan),'SP':np.where(gate,spp,np.nan)}),
            'chrono_raw':(validation,{'P0':p0,'SP':spp})}
    for cohort,n in [('early',924),('pool',3688)]:
        t=folds[folds.cohort==cohort].set_index('idx',verify_integrity=True).sort_index()
        assert np.array_equal(t.index,np.arange(n))
        sc={j:t[j].to_numpy() for j in ['P0','SP']}
        frames[cohort]=(np.arange(n),sc)
        if cohort=='pool':frames['pool_comparison_only']=(validation,sc)
    rows=[];perf=[];lists=[];cache={};contrast=[]
    for name,(ids,sc) in frames.items():
        q,r,l,met,prs=evaluate(name,ids,sc,yr,labels,masks,chrono)
        rows+=q;perf+=r;lists+=l
        if name in ('chrono_raw','pool_comparison_only'):cache[name]=met,prs
        print('Calculated',name)
    (r0,c0),(r1,c1)=cache.values()
    for arm in ('SP','P0'):
        for j,label in enumerate(['AUC','AP']):
            z=r1[arm][:,j]-r0[arm][:,j]
            contrast.append([arm,0,label,z[0],*stats(z[1:])])
        for k in K:
            for label in ['tp','enrichment','recall']:
                z=c1[k,'all'][arm][label]-c0[k,'all'][arm][label]
                contrast.append([arm,k,label,z[0],*stats(z[1:])])
    cutrows=[]
    for scope,ids in [('train_frame',a.idx<924),('train_actual',pd.read_csv(D/'a_input/roster.csv').actual_train),('comparison',a.idx>=924),('admitted',gate)]:
        for cl,v in [('all',np.ones(len(a),bool)),('Ibc',labels==1)]:
            sub=cuts[ids&v]
            for label in ['count_pass','variability_pass','fit_pass','pass_all']:
                x=int((~sub[label]).sum())
                cutrows.append([scope,cl,label,len(sub),x,*wil(x,len(sub))])
    out=D/'a_results';out.mkdir()
    for fn,rr,cols in [('queues',rows,'population arm k subset n ibc reviews metric estimate lo hi draws method'),
                       ('ranking',perf,'population arm n ibc metric estimate lo hi draws'),
                       ('selected',lists,'population arm k idx year score label'),
                       ('cv_vs_chrono',contrast,'arm k metric estimate lo hi draws'),
                       ('cut_summary',cutrows,'population subtype criterion n excluded rate lo hi')]:
        write(out/(fn+'.csv'),pd.DataFrame(rr,columns=cols.split()))
    finish(out,dates={stage:[str(x.trigger_utc.min()),str(x.trigger_utc.max())] for stage,x in a.groupby('stage')},admitted=int(gate.sum()),admitted_Ibc=int((gate&(labels==1)).sum()),draws=B)
if __name__=='__main__':run()
