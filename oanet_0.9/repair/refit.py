"""Full Villar refit from authorized 0.9 detections, writing only in scratch."""
from fits import inputs,fit_pair
from repair.freeze import sha
from pathlib import Path
from joblib import Parallel,delayed
import pandas as pd,json
if __name__=='__main__':
    p,x=inputs()
    result=Parallel(n_jobs=4,batch_size=24,verbose=6)(delayed(fit_pair)(k,x[k],s=='later') for k,s in zip(p.parent,p.status))
    checks={}
    for key,rows in zip(['base','thin'],zip(*result)):
        df=pd.DataFrame([row for row in rows if row is not None])
        path=Path(f'tmp/refit_{key}.csv')
        df.to_csv(path,index=False)
        ref=Path(f'results/fits_{key}.csv')
        pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(ref),check_exact=True)
        checks[key]=dict(n=len(df),original=sha(ref),refit=sha(path))
    Path('verification/v2/curve_refit.json').write_text(json.dumps(checks,indent=2))
    print(checks)
