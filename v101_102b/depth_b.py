"""New quality information and failed color exposures for the original population."""
from archive_b import *
sys.path.insert(0,str(A))
import fetch_a as F
def retrieve(live):
    F.S=S/'depth';F.S.mkdir(exist_ok=True)
    prior=pd.read_csv(A/'results/information.csv')
    assert len(prior)==1493 and prior.object_id.is_unique
    # Reacquire detection quality with the deep real/bogus score and parent ID.
    F.COLS['detection']='oid,mjd,fid,candid,pid,ra,dec,magpsf,sigmapsf,rb,drb,drbversion,isdiffpos,diffmaglim,rfid,dubious,parent_candid'
    src=F.get(prior.object_id,'coverage',['detection','non_detection'],live)
    for k,v in src.items():print(k,len(v),v.oid.nunique(),flush=True)
    return src
if __name__=='__main__':retrieve('live' in sys.argv)
