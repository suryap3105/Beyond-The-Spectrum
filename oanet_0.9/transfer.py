"""Post-result analysis. Nothing here changes the locked experiment."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from models import matrices,predict
from cohorts import ROOT,RESULT
from evaluate import score,intervals

def main():
    p,d=matrices()
    # No ATLAS training changes. Only request predictions at original sampling.
    early=p[(p.survey=='ZTF')&(p.status=='train')].index
    target=p[(p.survey=='ZTF')&p.status.isin(['train','later'])].index
    base=d[(d.view=='base')&d.parent.isin(target)]
    out=predict(p,d,'ATLAS',target=base).set_index('parent')
    scores=pd.read_parquet(ROOT/'data/scores.parquet')
    test=scores.query("panel=='Transfer'").copy()
    results=[]
    coefs=[]
    for a in ['Villar_units','OANet']:
        late=test.query("view=='base'").set_index('parent')
        np.testing.assert_allclose(late[a],out.loc[late.index,a],rtol=0,atol=1e-12)
        def X(x):
            return logit(x.to_numpy().clip(.0001,.9999))[:,None]
        m=LogisticRegression(C=1,tol=1e-10).fit(X(out.loc[early,a]),p.loc[early,'y'])
        test[a+'_raw']=test[a]
        test[a]=m.predict_proba(X(test[a]))[:,1]
        coefs.append(dict(arm=a,n=len(early),positives=p.loc[early,'y'].sum(),
                     intercept=m.intercept_[0],slope=m.coef_[0,0]))
    g=test.query("view=='base'").set_index('parent').copy()
    for k in ['thin','half']:
        b=test[test.view==k].set_index('parent')
        for a in ['Villar_units','OANet']:
            g[a+'_'+k]=b[a]
    g['local_prior']=p.loc[early,'y'].mean()
    for a in ['Villar_units','OANet','Villar_units_raw','OANet_raw','local_prior']:
        results.append(dict(arm=a,**score(g,a)))
    g[['year','y','OANet','Villar_units','Villar_units_raw','OANet_raw']].to_csv(RESULT/'adapted_predictions.csv')
    pd.DataFrame(results).to_csv(RESULT/'adapted.csv',index=False)
    pd.DataFrame(coefs).to_csv(RESULT/'adaptation.csv',index=False)
    pd.DataFrame(intervals(g,True,'Villar_units')).to_csv(RESULT/'adapted_ci.csv',index=False)
    print(pd.DataFrame(results)[['arm','Brier','AP','hits','pred_mean']])

if __name__=='__main__':
    main()
