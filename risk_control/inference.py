"""Frozen inference. No outcome, prior model decision or supplied admission list is an input."""
from protocol import *
from temporal import predict as predict_temporal
from temporal import torch
from fits import fit_one
from physical import predict as predict_physical
from threadpoolctl import threadpool_limits
class Classifier:
    def __init__(self):
        self.cfg,params,_=locked()
        self.params=params[params.arm.eq('combined')].set_index(['survey','horizon'])
        self.nets={k:torch.load(W/f'final_{k}.pt',weights_only=True) for k in ['baseline','sparse']}
    def score(self,visits,metadata,h=90):
        if h not in DAYS:raise ValueError('Unknown observation horizon')
        if not visits or not metadata.index.is_unique or set(visits)!=set(metadata.index):
            raise ValueError('Supply one metadata row per physical parent')
        fields=['survey','catalog','zp','ext0','ext1']
        m=metadata.reindex(index=list(visits),columns=fields).copy()
        if not m.survey.isin(['ZTF','ATLAS']).all() or not np.isfinite(m[['zp','ext0','ext1']].to_numpy(float)).all():
            raise ValueError('Require survey, photometric zero point and extinction')
        c={}
        for k,a in visits.items():
            a=np.asarray(a,float)
            if a.ndim!=2 or a.shape[1]!=4 or not len(a) or not np.isfinite(a).all() or not np.isin(a[:,1],[0,1]).all() or np.any(a[:,2:]<=0):
                raise ValueError('Expect a time ordered detection episode of time, band, flux and error')
            c[k]=prefix(a[np.argsort(a[:,0],kind='stable')],h)
        with threadpool_limits(limits=1):
            nets={k:predict_temporal(state,m,c).xs(h,level='horizon') for k,state in self.nets.items()}
            ph=pd.DataFrame(index=m.index)
            for pre in ['known','free']:
                model,cols,_=joblib.load(W/f'final_{h}_{pre}.joblib')
                ph[pre+'_status']='insufficient'
                frame={}
                for k,r in m.iterrows():
                    a=c[k]
                    if len(a)<4 or np.ptp(a[:,0])<1:continue
                    z=r.catalog if pre=='known' and .0001<=r.catalog<=.5 else None
                    f=fit_one(a,r.survey,[r.ext0,r.ext1],z,r.zp)
                    ph.loc[k,pre+'_status']='failed' if f is None else 'fit'
                    if f is not None:frame[k]=f
                for col in ['score','IIb','pec','Ia']:ph[pre+'_'+col]=np.nan
                if frame:
                    q=pd.DataFrame.from_dict(frame,orient='index').reindex(columns=cols)
                    pred=predict_physical(model,q)
                    ph.loc[q.index,[pre+'_'+j for j in pred]]=pred.to_numpy()
            x=raw_scores(ph,nets['baseline'],nets['sparse'])
            s=apply(x,self.cfg['cuts'][str(h)],self.cfg['selected_weight'])
            res=pd.DataFrame(index=m.index)
            res['fit_status']=ph.known_status
            res['score']=s.combined_raw
            res['admitted']=s.combined_admit
            res['IIb_diagnostic']=x.IIb
            res['peculiar_diagnostic']=x.pec
            res['horizon']=h
            for survey,ids in m.groupby('survey').groups.items():
                tau=self.params.at[(survey,h),'threshold']
                res.loc[ids,'decision']=decisions(s.loc[ids,'combined'],res.loc[ids,'admitted'],False,None if pd.isna(tau) else tau)
                res.loc[ids,'calibration_available']=pd.notna(tau)
            return res
if __name__=='__main__':
    classifier=Classifier()
    m,c=data()
    _,_,p=locked()
    q=p.xs(90,level=1)
    ids=list(dict.fromkeys([*q.index[q.combined_call.eq('automatic')][:2],*q.index[q.status.ne('fit')][:2],
                             *m.index[m.survey.eq('ATLAS')&m.role.eq('calibration')][:1],
                             *m.index[m.role.eq('outer')&m.catalog.isna()][:1],*q.index[q.combined_call.eq('not_selected')][:2]]))
    for h in DAYS:
        r=classifier.score({k:c[k] for k in ids},m.loc[ids],h)
        e=p.xs(h,level=1).loc[ids]
        np.testing.assert_allclose(r.score,e.combined_raw,atol=3e-5,rtol=1e-4)
        assert (r.decision==e.combined_call).all()
        print('Raw frozen replay',h,len(ids),flush=True)

