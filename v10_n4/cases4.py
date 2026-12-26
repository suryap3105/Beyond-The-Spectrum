from lib4 import *
def main():
 a=table(Q/'deficit45.csv');a=a.loc[a.reset_index().set_index('parent').loc[cases].oid]
 h=table(P/'ledger.csv').loc[a.index]
 z=a.join(h[['H_p_Ia','H_p_II','H_p_Ibc','H_call','peak','colours','repeat','rise','decline','snr','missing','trigger']])
 z['original_H_preference']=h[['H_p_Ia','H_p_II','H_p_Ibc']].idxmax(axis=1).str[4:]
 z['priority']=np.arange(1,9)
 z['test']=['II plateau versus stripped decline and independent H/He typing','Recover the first repeated g/r epoch, check whether a rise is supported','Blind Si versus He assessment and colour phase','Search for a second precise colour before inferring the decline','Check trigger and pre-trigger limits against II cooling','Separate near-peak from late colour evolution','Test II plateau duration and late red decline','Check colour evolution against peculiar Ia']
 save(z.reset_index(),'priority8.csv')
 _,full,lim,*_=joblib.load(N/'observed.joblib')
 visits=[]
 for o in a.index:
  for t,b,f,e in full[o]:visits.append([o,a.at[o,'parent'],t,t-full[o][0,0],'gr'[int(b)],f,e,f/e])
 save(pd.DataFrame(visits,columns='oid parent mjd day band flux sigma snr'.split()),'priority_photometry.csv')
 spec=pd.read_csv(PP/'results/spectrum_records.csv')
 save(spec[spec.parent.isin(cases)],'priority_spectra.csv')
 v=pd.read_csv(Q/'observed_changes.csv')
 v=v[v.oid.isin(a.index)]
 calls=pd.read_csv(PP/'results/scores.csv.gz').query("role=='evaluation' and kind=='stream'")
 calls=calls[calls.oid.isin(a.index)].sort_values(['oid','day'])
 for c in ['Ia','II']:calls['increment_'+c]=np.log(calls.fusion_Ibc/calls['fusion_'+c]).groupby(calls.oid).diff()
 save(calls,'priority_ledger.csv');save(v,'priority_interventions.csv')
 print(z[['parent','n','rival','H_p_Ibc','fusion_Ibc','spectra','colours','repeat','peak']].round(4).to_string(index=False))
if __name__=='__main__':main()
