"""Post-lock diagnostics only. No threshold is fed back into candidate classification."""
from metrics import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from scipy.stats import ks_2samp,binomtest
from scipy.special import expit
from io import BytesIO
from zipfile import ZipFile
def conformal(cal,tgt,features):
    x=pd.concat([cal[features],tgt[features]])
    x=x.replace([np.inf,-np.inf],np.nan).fillna(-1.)
    d=np.r_[np.zeros(len(cal)),np.ones(len(tgt))]
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    prob=cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000)),x,d,cv=cv,
                          method='predict_proba')[:,1]
    prob=prob.clip(.0001,.9999)
    ratio=prob/(1.-prob)*len(cal)/len(tgt)
    weights=ratio.clip(.1,10)
    def conformity(s):
        p=expit(s.combined_raw.to_numpy())
        return np.where(s.y,1-p,p)
    a=conformity(cal)
    b=conformity(tgt)
    test=expit(tgt.combined_raw.to_numpy())
    out=dict(domain_auc=roc_auc_score(d,prob),clipped_share=np.mean(weights!=ratio))
    for scheme,w in [('ordinary',np.ones_like(weights)),('weighted',weights)]:
        source=w[:len(cal)]
        new=w[len(cal):]
        order=np.argsort(a)
        cumulative=np.cumsum(source[order])
        k=np.searchsorted(cumulative,.9*(source.sum()+new),side='left')
        q=np.r_[a[order],np.inf][k]
        out[scheme+'_ess']=source.sum()**2/(source@source)
        interval(out,scheme+'_coverage',int((b<=q).sum()),len(tgt))
        out[scheme+'_mean_size']=np.mean((test<=q).astype(int)+((1-test)<=q))
        out[scheme+'_infinite']=int(np.isinf(q).sum())
    return out
def run():
    v,q=outer()
    m=pd.read_parquet(W/'parents.parquet')
    z=q.xs(90,level=1)
    d=m.loc[z.index].join(z)
    labels=pd.concat([truth(['calibration']),v.label])
    d['y']=labels.loc[d.index].map(group).eq(1)
    d['no_physical']=d.status.ne('fit').astype(int)
    d['available_z']=d.redshift_available.astype(int)
    d['one_band']=d.bands.eq(1).astype(int)
    d['sparse_flag']=d.n.lt(14).astype(int)
    d['cadence']=d.cadence.fillna(-1)
    d['max_gap']=d.max_gap.fillna(-1)
    covariates=['n','span','cadence','max_gap','depth','peak','snr','one_band','available_z','no_physical','sparse_flag']
    cal=d[d.survey.eq('ZTF')&d.role.eq('calibration')]
    rows=[];ret=[];explore=[]
    for yr,g in d.groupby('year'):
        for s,t in g.groupby('survey'):
            ctrl=t[~t.y]
            fp=int(ctrl.combined_call.eq('automatic').sum())
            r=dict(**config(),**cohort(yr,t,t.y),survey_share=len(t)/len(g),sparse=int(t.sparse_flag.sum()),
                fit=int(t.status.eq('fit').sum()),insufficient=int(t.status.eq('insufficient').sum()),failed=int(t.status.eq('failed').sum()),
                score_median=t.combined_raw.median(),score_q99=t.combined_raw.quantile(.99),fp=fp if s=='ZTF' else None,
                uncertain=int(t.combined_call.eq('uncertain').sum()))
            if yr>2020:
                interval(r,'fpr',fp,len(ctrl))
                interval(r,'recall',int(t.loc[t.y,'combined_call'].eq('automatic').sum()),int(t.y.sum()))
                r['fpr_excess_p']=binomtest(fp,len(ctrl),ALPHA,alternative='greater').pvalue
                explore.append(dict(**config(),period=yr,parents=len(t),positives=int(t.y.sum()),**conformal(cal,t,covariates)))
                for key in covariates+['physical_raw','temporal_raw','combined_raw','combined']:
                    left=cal[key].dropna().astype(float)
                    right=t[key].dropna().astype(float)
                    dist=ks_2samp(left,right,method='asymp')
                    rows.append(dict(**config(),period=yr,feature=key,n_cal=len(left),n_eval=len(right),
                         median_cal=left.median(),median_eval=right.median(),mean_cal=left.mean(),mean_eval=right.mean(),
                         ks=dist.statistic,nominal_p=dist.pvalue))
            ret.append(r)
    pd.DataFrame(rows).to_csv(VAL/'distribution_shift.csv',index=False)
    pd.DataFrame(ret).to_csv(VAL/'annual_monitor.csv',index=False)
    pd.DataFrame(explore).to_csv(VAL/'covariate_shift_sensitivity.csv',index=False)
    print('Annual monitoring and separate assumption-dependent sensitivity completed',flush=True)

def packets():
    # Only matched, randomized, already exposed historical spectra. No headers with names or types.
    request=pd.read_csv(V/'acquisition_log.csv')
    ledger=design()
    out=V/'coded_spectra'
    out.mkdir(exist_ok=True)
    rows=[]
    for i,r in request.iterrows():
        assert ledger.at[r['name'],'draw'] and ledger.at[r['name'],'token']==r.token
        import re
        assert re.fullmatch('202[123][a-z]+',r['name'])
        with ZipFile(BASE/'oanet_0.9/tmp/observed'/(r['name']+'.zip')) as z:
            data=z.read(r.file)
        assert hashlib.sha256(data).hexdigest()==r.sha
        x=np.genfromtxt(BytesIO(data),usecols=(0,1))
        f=out/f'{r.token}_{i:04}.csv'
        np.savetxt(f,x,delimiter=',',header='wavelength_A,flux_density',comments='',fmt='%.17g')
        rows.append(dict(token=r.token,epoch_days=r.time,path=f.name,sha256=sha(f)))
    pd.DataFrame(rows,columns=['token','epoch_days','path','sha256']).to_csv(V/'packet_index.csv',index=False)
    print('Coded spectra',len(rows),flush=True)
if __name__=='__main__':run();packets()

