"""Exploratory control. Same model and histories for fitting, with only time and filter in the score."""
from forecast_v import *
def clock_only(h):
    a=np.zeros_like(h);a[...,:2]=h[...,:2];return a
def main():
    lock();h,y,sp,ref,s,curves,cost=parent_data()
    orig=training(h,y,sp,curves)
    ds=(clock_only(orig[0]),)+orig[1:]
    results={}
    for k in range(5):
        tr=roles(h,k)[0]
        results[f'p{k}'],results[f'q{k}']=model(ds,tr)
    np.savez_compressed(D/'time_params.npz',**results)
if __name__=='__main__':main()
