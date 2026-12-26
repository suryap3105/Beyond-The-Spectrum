"""Offline final computations. Share imports within the process, enforce all the stage boundaries."""
import sys,time
from common_h import R,M,L,F,P
def main():
    if (P/'reproduction.json').exists():raise FileExistsError('Use the saved audit or a fresh copy')
    import predict_h,risk_h,report_h,compare_h
    for name,job in [('predict',predict_h.run),('risk',risk_h.build),('report',report_h.run),('compare',compare_h.run)]:
        if len(sys.argv)>1 and name not in sys.argv[1:]:continue
        print('Start',name,flush=True)
        job()
if __name__=='__main__':main()
