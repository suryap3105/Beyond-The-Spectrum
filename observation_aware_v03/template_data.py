"""Read the authors' numeric data without importing or executing serialized objects."""
import pickletools
from collections import Counter
import numpy as np
from sources import P, norm, table, json, blob

def load_arrays():
    data=(P/"all_data.pkl").read_bytes()
    tree=json.loads((P/"tree.json").read_bytes())
    assert blob(data)==next(x["sha"] for x in tree["tree"] if x["path"]=="maketemplates/data/all_data.pkl")
    # Interpret only the dictionary and numeric array grammar used in this pinned file.
    stack=[]; marks=[]; memo=[]
    for code,v,_ in pickletools.genops(data):
        op=code.name
        if op in ("PROTO","FRAME"):continue
        if op=="MARK":marks.append(len(stack))
        elif op=="MEMOIZE":memo.append(stack[-1])
        elif op in ("BINGET","LONG_BINGET"):stack.append(memo[v])
        elif op=="EMPTY_DICT":stack.append({})
        elif op=="NONE":stack.append(None)
        elif op=="NEWFALSE":stack.append(False)
        elif op=="NEWTRUE":stack.append(True)
        elif op in ("BININT","BININT1","BININT2","SHORT_BINUNICODE","SHORT_BINBYTES","BINBYTES"):stack.append(v)
        elif op in ("TUPLE","TUPLE1","TUPLE3"):
            start=marks.pop() if op=="TUPLE" else len(stack)-int(op[-1])
            stack[start:]=[tuple(stack[start:])]
        elif op=="STACK_GLOBAL":
            token=tuple(stack[-2:])
            assert token in {("numpy","dtype"),("numpy","ndarray"),("numpy.core.multiarray","_reconstruct")}
            stack[-2:]=[token]
        elif op=="REDUCE":
            fun,args=stack[-2:]
            if fun==("numpy","dtype"):
                assert args[0] in ("f4","f8")
                value=args[0]
            else:
                assert fun==("numpy.core.multiarray","_reconstruct") and args==(('numpy','ndarray'),(0,),b'b')
                value="array"
            stack[-2:]=[value]
        elif op=="BUILD":
            state=stack.pop()
            if stack[-1]=="array":
                ver,shape,dtype,order,raw=state
                assert ver==1 and len(shape)==1 and not order and dtype in ("f4","f8")
                arr=np.frombuffer(raw,dtype="<"+dtype)
                assert arr.shape==shape
                stack[-1]=arr
            else:assert state[1]=="<" and stack[-1] in ("f4","f8")
        elif op in ("SETITEMS","SETITEM"):
            i=marks.pop() if op=="SETITEMS" else len(stack)-2
            rec=stack[i-1]
            for j in range(i,len(stack),2):
                assert stack[j] not in rec
                rec[stack[j]]=stack[j+1]
            del stack[i:]
        elif op=="STOP":
            assert len(stack)==1 and not marks
            return stack[0]
        else:raise ValueError(op)
    raise ValueError("incomplete array archive")


def canonical(s):
    return norm(s).replace("sdssii","sdss")


if __name__=="__main__":
    x=load_arrays()
    keys={canonical(r["oid"]) for r in table()}
    print(len(x),keys-{canonical(y) for y in x},{canonical(y) for y in x}-keys)
    print(Counter(v["type"] for v in x.values()))
    v=x['ASASSN-14ms']['V']
    print([(k,z.shape,z[:2]) for k,z in v.items()])
    print(sum(len(w['y_mag']) for v in x.values() for k,w in v.items() if k!="type"))
