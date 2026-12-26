"""Read only 4,577 historical development parents. No D, E or qualification outcome use."""
from pathlib import Path
import numpy as np,pandas as pd,joblib
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
P=Path(__file__).resolve().parent;root=P.parent;C=root/'v101_102c/results'
def report(rows,key):
    t=pd.DataFrame(rows);t.to_csv(P/(key+'.csv'),index=False);return t
def load():
    q=np.load(root/'v101_102e/results/repair_oof.npz')
    h=pd.read_csv(root/'v101s/results/joint_parents.csv',index_col=0).loc[q['ids']]
    assert np.array_equal(h.truth.map({'Ia':0,'II':1,'Ibc':2}),q['y']) and q['test'].all()
    h=h[~h.quality];v=q['frozen'][q['sp']]
    a=np.load(C/'calls.npz');assert np.array_equal(h.index,a['ids'][:len(h)])
    modes={n:a['conditional'][i,:len(h)] for i,n in enumerate(a['modes'])}
    np.testing.assert_allclose(v,modes['guard'],atol=1e-8)
    t=pd.read_csv(C/'schedules.csv',float_precision='round_trip')
    res={k:g.set_index('object_id').loc[h.index] for k,g in t[t['mode'].isin(['guard','ordinary','full'])].groupby('mode')}
    return h,q['y'][q['sp']],modes,res
def run():
    h,y,mods,res=load();v=mods['guard'];ok=v[:,3]>=0;p=v[:,:3];d=v[:,3].astype(int)
    tt=y==2;g=res['guard']
    cf=pd.crosstab(pd.Series(y,name='actual'),pd.Series(d,name='called')).reindex(index=[0,1,2],columns=[0,1,2,-1],fill_value=0)
    cf.columns=['Ia','II','Ibc','unscored'];cf.index=['Ia','II','Ibc'];cf.to_csv(P/'confusion.csv')
    print(cf)
    rows=[]
    for k,l in enumerate(cf.index):
        j=y==k;b=j&ok;tp=sum(j&(d==k));calls=sum(d==k)
        lo,hi=binomtest(int(tp),int(sum(j))).proportion_ci()
        rows.append(dict(truth=l,total=sum(j),tp=tp,called=calls,precision=tp/calls,recall=tp/sum(j),rec_lo=lo,rec_hi=hi,
                         f1=2*tp/(calls+sum(j)),mean_log_loss=-np.log(p[b,k]).mean(),median_true_p=np.median(p[b,k])))
    print(report(rows,'class_scores').round(4).to_string(index=False))
    assert abs(np.mean([a['f1'] for a in rows])-.42762386885230375)<1e-9
    q=np.argmax(p[ok],axis=1);print('argmax TP FP =',sum((q==2)&tt[ok]),sum((q==2)&~tt[ok]))
    print('CI precision',binomtest(9,21).proportion_ci())
    rows=[]
    for key,s in [('guard',v),('ordinary',mods['ordinary']),('full',mods['full'])]:
        j=s[:,3]>=0
        for family,mask,score in [('all',j,s[:,2]),('Ia_Ibc',j&(y!=1),s[:,2]/(s[:,0]+s[:,2])),('II_Ibc',j&(y!=0),s[:,2]/(s[:,1]+s[:,2])),('Ia_Ibc_rawscore',j&(y!=1),s[:,2])]:
            t=tt[mask];prob=score[mask];r=np.argsort(-prob,kind='stable')
            last=np.r_[np.diff(prob[r])!=0,True];tp=t[r].cumsum()[last];fp=(~t[r]).cumsum()[last]
            tar=int(np.ceil(.60*t.sum()))
            row=dict(view=key,population=family,n=sum(mask),Ibc=sum(t),AP=ap(t,prob),AUC=auc(t,prob),target=tar,
                     fp_at60=fp[tp>=tar][0],fpr_at60=fp[tp>=tar][0]/sum(~t))
            for pct in [1,2,4,10]:
                q=fp<=pct/100*sum(~t);row['tp_at_'+str(pct)]=np.max(tp[q],initial=0)
            if family=='all':
                row['FP_for50']=fp[tp>=50][0];row['FP_for50_over_all']=row['FP_for50']/sum(~tt)
                fr=np.flatnonzero(tp>=50)[0];row['tied_TP']=tp[fr];row['raw_P']=tp[fr]/(tp[fr]+fp[fr])
                for k in [10,25,50,100,200,300]:row['found_top'+str(k)]=sum(t[r[:k]])
            rows.append(row)
    z=report(rows,'ranking');print(z.iloc[:4].round(4).to_string(index=False))
    rows=[]
    def stats(name,label,j):
        b=j&ok;pos=j&tt;posok=b&tt;neg=j&~tt
        rows.append(dict(group=name,level=label,n=sum(j),Ibc=sum(pos),eligible=sum(b),eligible_Ibc=sum(posok),tp=sum(pos&(d==2)),
              FP=sum(neg&(d==2)),to_Ia=sum(pos&(d==0)),to_II=sum(pos&(d==1)),rank1=sum(tt[b]&(p[b].argmax(1)==2)),
              AP=ap(tt[b],v[b,2]) if len(np.unique(tt[b]))==2 else np.nan,median_Ibc_score=np.median(v[posok,2]) if posok.any() else np.nan,
              repeated_Ibc=sum(pos&g['repeat'].values),median_elapsed=np.median(g.elapsed.values[j]),median_measured=np.median(g.measured.values[j])))
    for tag,s in [('total',np.repeat('all',len(h))),('fold',h.fold),('source',h.source),('color',np.where(g['repeat'],'repeat',np.where(g.paired,'pair','no_pair'))),
                  ('nights',pd.cut(g.elapsed,[-1,5,10,20,90])),('subtype',h.subtype),('year',h.year)]:
        for a in pd.unique(s):stats(tag,str(a),np.asarray(s==a))
    z=report(rows,'slices');print(z[z.group.isin(['total','color','fold','source'])].round(3).to_string(index=False))
    row=[]
    for k in range(5):
        a=np.load(root/f'v102s/results/rotations/rot{k:02}.npz');m=np.load(root/'v101_102e/results/repair_oof.npz')
        assert np.array_equal(m['ids'][a['ix']][m['sp'][a['ix']]],h.index[h.fold==k]) or set(m['ids'][a['ix']][m['sp'][a['ix']]])==set(h.index[h.fold==k])
        for key in ('tr','ca','th','ix'):
            i=a[key];sp=m['sp'][i];target=m['y'][i]==2
            row.append(dict(fold=k,role=key,total=len(i),Ibc=sum(target),sparse=sum(sp),sparse_Ibc=sum(target&sp)))
    report(row,'support')
    rows=[]
    for mode in ['ordinary','guard','full']:
        v=mods[mode];b=v[:,3]>=0;pos=tt&b;a=res[mode]
        for tag,j in [('everyone',np.ones(len(h),bool)),('Ibc',tt),('Ia',y==0),('II',y==1)]:
            rows.append(dict(view=mode,group=tag,n=sum(j),paired=sum(j&a.paired),repeated=sum(j&a['repeat']),precise=sum(j&a.precise_repeat),
                   short=sum(j&(a.elapsed<5)),span_med=np.median(a.elapsed[j]),meas_med=np.median(a.measured[j]),classifiable=sum(j&b),calls=sum(j&(v[:,3]==2)),
                   full_tp_new=sum(j&tt&(d!=2)&(v[:,3]==2)),full_tp_lost=sum(j&tt&(d==2)&(v[:,3]!=2))))
    print(report(rows,'visibility').iloc[[4,5,8,9]].round(3).to_string(index=False))
    tr=g[g['repeat']&tt];print('Ibc change >2sigma',sum(abs(tr.color_change)>2*tr.color_sigma),len(tr))
    a=np.load(root/'v101_102e/results/repair_oof.npz');well=~a['sp'];print('full classes',np.bincount(y))
    assert (sum(tt&(d==2)),sum(~tt&(d==2)),sum(tt&ok))==(9,12,81)
if __name__=='__main__':run()
