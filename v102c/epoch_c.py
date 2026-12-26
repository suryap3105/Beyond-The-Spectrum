from core_c import *
import requests,io
p=S/'dr2_epochs.csv'
url='https://ztfcosmo.in2p3.fr/download/tables__snia_data.csv'
if __name__=='__main__':
    if not p.exists():
        r=requests.get(url,timeout=(15,55));r.raise_for_status()
        x=pd.read_csv(io.BytesIO(r.content))
        print(x.shape,list(x)[:48],flush=True)
        ids={s[:12] for s in (S/'apjabb13bt3_mrt.txt').read_text().splitlines() if s.startswith('ZTF18')}
        y=x[x.ztfname.isin(ids)][[k for k in x if k in ['ztfname','t0','t0_err','t0err','t0_error','good_lcfit','good_coverage','t0_err','fit_quality']]].copy()
        assert 't0' in y and len(y)>0
        y.to_csv(p,index=False)
        p.with_suffix('.json').write_text(json.dumps(dict(url=url,sha256=B.sha(p),response_sha256=hashlib.sha256(r.content).hexdigest())))
    print(pd.read_csv(p).describe().round(3).to_string())
