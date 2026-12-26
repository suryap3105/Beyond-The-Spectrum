"""Adapter for the frozen gri policy. Use the event ID as the roster key, never RA.
The original attempt wrote a valid registry then two empty joins. Keep those files intact.
"""
from core6 import *
import gri6
def roster(path):
 assert path.name=='des_roster.csv'
 return pd.read_csv(path,low_memory=False).set_index('oid',verify_integrity=True)
def write(x,name):
 if name=='des_registry.csv' and (O/name).exists():
  prev=pd.read_csv(O/name).set_index('oid')
  new=x.set_index('oid')
  pd.testing.assert_frame_equal(prev[new.columns],new,check_dtype=False,rtol=1e-7)
  return
 if name in ['des_scores.csv','i_features.csv']:name='matched_'+name
 save(x,name)
def run():
 lock('adapter',[W/'des_run6.py',W/'gri6.py'])
 gri6.table=roster;gri6.save=write
 gri6.run()
if __name__=='__main__':run()
