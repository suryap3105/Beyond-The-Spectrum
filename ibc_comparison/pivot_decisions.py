"""Apply the earlier cost powers without selecting a cutoff from the held samples."""
from candidate import Candidate,CACHE,CL,pd,np,OA
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix


def run():
    rows=[]
    tr=pd.read_csv(OA/'results/parents.csv').query("status=='train'")
    for survey in ['ZTF','ATLAS']:
        model=Candidate(survey)
        prior=tr[tr.survey==survey].family.value_counts(normalize=True).reindex(CL).values
        for v in ['queue','thin']:
            d=pd.read_csv(CACHE/(v+'_'+survey+'.csv'),index_col='parent',float_precision='round_trip')
            for arm in ['final','blind']:
                m=d[[arm+'_Ia',arm+'_II',arm]].copy()
                m.columns=CL
                for alpha in [0,.5,1]:
                    dec=model.decide(m,alpha)
                    assert dec.equals((m/prior**alpha).idxmax(axis=1))
                    pos=dec.eq('Ibc')
                    r=confusion_matrix(d.family,dec,labels=CL)
                    rows.append(dict(survey=survey,view=v,arm=arm,power=alpha,accuracy=accuracy_score(d.family,dec),
                         macro3=f1_score(d.family,dec,average='macro'),F1=f1_score(d.y,pos),TP=int(d.y@pos),
                         FP=int((1-d.y)@pos),Ia=r[0,2],IIb=(pos&d.label.eq('SN IIb')).sum(),
                         TP_sparse=int((d.n_seen.lt(14)&pos)@d.y),recall=(d.y@pos)/d.y.sum(),
                         precision=(d.y@pos)/max(pos.sum(),1),matrix=r.tolist()))
    out=pd.DataFrame(rows)
    print(out.query("view=='queue'").round(4).to_string(index=False))
    out.to_csv(CACHE/'decisions.csv',index=False)


if __name__=='__main__':
    run()
