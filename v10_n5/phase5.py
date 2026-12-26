from base5 import *
def freeze():
 seal('parents',[W/'design.md',W/'cohort5.py',*[O/k for k in ['roles.csv','adjudication_log.csv','envelope_roster.csv','envelope_annotations.csv','spectra_manifest.csv','identity_resolution.csv','yse.csv','yse_phot.csv.gz']],S/'requests.txt',S/'older.txt',*S.glob('SN[0-9]*.json.gz')])
if __name__=='__main__':
 if 'refresh' in sys.argv:
  import cohort5
  cohort5.archival();cohort5.forms()
 freeze()
 import observability5
 observability5.run()
