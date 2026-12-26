from base5 import *
def check():
 assert not table(O/'envelope_roster.csv').ZTF.any()
 a=pd.read_csv(O/'observability_ceiling.csv')
 assert (a[a.panel=='strict common'].n==0).all()
 b=pd.read_csv(O/'identifiability.csv')
 assert len(b)>0
 write([dict(stage='A',advance=False,reason='original spectra pending and zero independent double reviews'),
 dict(stage='B',advance=False,reason='empty five-arm intersection'),
 dict(stage='C',advance=False,reason='no external physical truth, library-only posterior excluded from recovery')],'stage_decisions.csv')
 seal('development',[W/'design.md',W/'parents.json',W/'recovery5.py',W/'observability5.py',O/'stage_decisions.csv',O/'historical_H.csv.gz',T/'H_external.csv.gz',T/'historical_features.csv.gz',O/'roles.csv'])
if __name__=='__main__':check()
