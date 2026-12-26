"""Record the three jobs submitted via Brave so the earlier fetcher can safely resume them."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import A, RAW, dump, require, queue, sha
from photometry import decode

JOBS=A.parent/'observation_aware_v07_atlas_jobs'


def record(base,jobs,finished=False):
    for j in jobs:
        d=base/j['name']
        d.mkdir(parents=True,exist_ok=True)
        url='https://fallingstar-data.com/forcedphot/queue/'+j['task']+'/'
        args={k:j[k] for k in ('ra','dec','mjd_min')}
        state=d/'task.json'
        task=dict(url=url,fields=args)
        if state.exists():
            require(json.loads(state.read_bytes())==task,'existing task conflict')
        else:
            require(not (d/'result.txt').exists(),'unbound result')
            with state.open('x',encoding='utf8') as f:
                json.dump(task,f,sort_keys=True,indent=2)
        if not finished:
            continue
        src=RAW/('job'+j['task']+'.txt')
        data=src.read_bytes()
        n=len(decode(data,j))
        dest=d/'result.txt'
        if not dest.exists():
            with dest.open('xb') as f:
                f.write(data)
        require(sha(src)==sha(dest),'existing bytes conflict')
        receipt=dict(target=j['name'],fields=args,sha256=sha(src),rows=n,admitted=False)
        if (d/'receipt.json').exists():
            require(json.loads((d/'receipt.json').read_bytes())==receipt,'existing receipt conflict')
        else:
            dump(d/'receipt.json',receipt)


if __name__=='__main__':
    require(sys.argv[1:] in (['reserve'],['finish']),'reserve or finish')
    record(JOBS,queue(),sys.argv[1]=='finish')
    print('Checked 3 local job records. No network access.')
