import sys,json,hashlib
from pathlib import Path
from functools import lru_cache
from collections import Counter
import event_level,max_block,robust_bound
D=Path(__file__).resolve().parents[1]
Q=D.parent/"v10_n8_qualification_102"
sys.path.insert(0,str(Q))
import design as v
def pin():
    assert hashlib.sha256((Q/"manifest.json").read_bytes()).hexdigest()=="a57ec24c57146d529dbf64f8fb355ac1069320667c6505386a2ac00ef2048d1a"
    for p,h in json.loads((Q/"manifest.json").read_bytes()).items():
        assert hashlib.sha256((Q/p).read_bytes()).hexdigest()==h
    assert v.P["calibration_error"]==.01 and v.P["qualification_error"]==.04
    assert list(v.P["positive_minima"].values())==[30,30,15,10,15]
def pattern(n,name):
    seed={"unequal":(1,1,1,2,1,1,1,4,1,1,1,1,1,10),"iid":(1,),"ten":(10,),"pairs":(2,)}
    if name=="giant":return (n//2,)+(1,)*(n-n//2)
    if name=="sparse":return (4,)+(2,)*(n//150)+(1,)*(n-4-2*(n//150))
    series=seed[name]
    a=list(series)*(n//sum(series));left=n-sum(a)
    for b in series:
        if not left:break
        a.append(min(left,b));left-=a[-1]
    return tuple(a)
@lru_cache(None)
def compare(b,u=0,identified=True):
    n=sum(b)+u
    c=robust_bound.solve(b,n,identified,u)
    assert robust_bound.verify(c)
    return dict(event=event_level.rank(v,n),maximum=max_block.rank(v,b,u) if identified else 0,
                robust=c["rank"]),c
