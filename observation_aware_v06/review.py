"""Signed inventory verification and independent intake. No invented custodian or release signature."""
from core6 import *
sys.path.insert(0,str(D/"decisions"))
import engine6 as eng
from verify6 import PUBLIC

def inventory():
    require(read(D/"ledger/public_key.json")["public_key"]==PUBLIC,"unknown inventory key")
    return eng.verify()

def apply_journal(key,reg,folder,event=None):
    ctx=inventory();check()
    folder=folder.resolve()
    for root in [D,*PINS]:require(not folder.is_relative_to(root),"journal must be external")
    folder.mkdir(exist_ok=True,parents=True)
    files=sorted(folder.glob("*.json"))
    require([p.name for p in files]==["%08d.json"%(i+1) for i in range(len(files))],"journal sequence gap")
    old=[read(f) for f in files]
    events=old if event is None else old+[event]
    out=eng.apply(ctx,events,reg,key)
    if event is not None:dump(folder/("%08d.json"%len(events)),event)
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    a=sys.argv[1:]
    if a==["verify"]:inventory()
    elif len(a) in (4,5) and a[0]=="journal":
        apply_journal(a[1],read(Path(a[2])),Path(a[3]),read(Path(a[4])) if len(a)==5 else None)
    else:raise SystemExit("Use verify, or journal PUBLIC_HEX SIGNED_REGISTRY EXTERNAL_FOLDER [SIGNED_RECEIPT]")
