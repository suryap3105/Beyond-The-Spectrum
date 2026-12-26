"""Snapshot public source responses, without joining predictions or review status."""
import sys,re,hashlib,datetime as dt,json,gzip,io,time,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent;R=P/'results';D=ROOT/'v101_102d_replication';S=P/'sources'
for p in [R,S]:p.mkdir(exist_ok=True)
sys.path.insert(0,str(D))
import archive_d as A
A.S=S
NOW=(pd.Timestamp('2026-12-17')-pd.Timestamp('1858-11-17')).days
def snapshot(live):
    feeds=[(f'sn{y}',A.API+'resolver',dict(resolver='tns',name=f'SN {y}',nmax=200000),True,'list') for y in [2026,2025,2024,2023]]
    feeds+=[('bts'+str(y),'https://sites.astro.caltech.edu/ztf/bts/explorer.php',dict(f='s',format='csv',startpeakdate=f'{y}-01-01',endpeakdate=f'{y}-12-16' if y==2026 else f'{y}-12-31',subsample='all'),False,'bytes') for y in [2026,2025,2024,2023]]
    feeds+=[(f'log{y}',f'https://www.rochesterastronomy.org/sn{y}/upd{y%100}.html',None,False,'bytes') for y in [2026,2025,2024,2023]]
    def get(t):
        name,url,params,post,kind=t
        try:
            b=A.request(name,url,live,params,post,kind)
            print(name,len(b),b[:155] if kind=='bytes' else list(b[0]),flush=True)
        except Exception as e: print(name,str(e)[:125],flush=True)
    print('Cutoff',NOW,flush=True)
    with ThreadPoolExecutor(2) as w:list(w.map(get,feeds))
if __name__=='__main__':snapshot('live' in sys.argv)
