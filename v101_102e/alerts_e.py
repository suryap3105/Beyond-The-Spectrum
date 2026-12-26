"""Independent check for missed direct triggers against public alert packets. No replacement of a frozen primary trigger."""
from fetch_e import *
import re
def recover(live):
    h=pd.read_csv(R/'coverage.csv',index_col=0)
    keys=sorted(h.index.tolist());rows=[]
    for i in range(0,len(keys),32):
        ids=keys[i:i+32]
        cols='objectId,jd,fid,isdiffpos,magpsf,sigmapsf,rb,drb,candid,pid,ra,dec,nbad,fwhm,exptime,field'
        # Use the Fink historical time limit explicitly and retain only pre-window rows.
        A.END=61375.
        w=A.request('packets/b'+str(i),A.API+'objects',live,dict(objectId=','.join(ids),columns=','.join('i:'+k for k in cols.split(',')),withupperlim=False),True,'alerts',1.)
        rows.extend(w)
    t=pd.DataFrame(rows).rename(columns=lambda c:c[2:]);t['mjd']=t.jd-2400000.5
    for k in ['rb','drb','magpsf','sigmapsf','fwhm','nbad','ra','dec']:t[k]=pd.to_numeric(t[k],errors='coerce')
    ref=h.loc[t.objectId];sep=np.hypot((t.ra.values-ref.ra.values)*np.cos(np.deg2rad(ref.dec.values)),t.dec.values-ref.dec.values)*3600
    good=t[(sep<=1.5)&t.isdiffpos.isin(['1','t',1])&t.rb.ge(.55)&t.drb.ge(.9)&t.nbad.eq(0)&t.fwhm.between(.3,4)&t.magpsf.between(0,40)&t.sigmapsf.gt(0)&t.sigmapsf.le(1/(.4*np.log(10)*5))]
    w=h[['parent','status','candidate_class','trigger','discovery','role']].copy()
    w['packet_rows']=t.groupby('objectId').size().reindex(w.index,fill_value=0)
    w['direct']=good.groupby('objectId').size().reindex(w.index,fill_value=0)
    w['first']=good.groupby('objectId').mjd.min()
    w['nights']=good.assign(day=np.floor(good.mjd)).groupby('objectId').day.nunique().reindex(w.index,fill_value=0)
    w.to_csv(R/'second_broker.csv')
    print(len(t),'raw and',len(good),'quality detections',flush=True)
    print(w[(w.candidate_class=='Ibc')&~w.status.isin(['sparse','well'])].to_string())
if __name__=='__main__':recover('live' in sys.argv)
