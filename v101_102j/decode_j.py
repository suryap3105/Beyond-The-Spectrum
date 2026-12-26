"""Data-only interpreter for the two published array formats. No deserialization calls or global resolution."""
from template_j import *
import pickletools,numpy as np
class Record(dict):
    def __init__(self,kind,args):
        super().__init__();self.kind=kind;self.args=args;self.state=None
def numeric(dt,b):
    kind=dt.args[0]
    if kind not in ('f8','f4','i8','i4','u8','b1','?'):return None
    return np.frombuffer(b,dtype=kind)
def read(data):
    stack=[];memo={};mark=object()
    def items():
        i=len(stack)-1
        while i>=0 and stack[i] is not mark:i-=1
        assert i>=0
        part=stack[i+1:];del stack[i:];return part
    for op,x,pos in pickletools.genops(data):
        n=op.name
        if n in ('PROTO','FRAME'):continue
        if n=='STOP':assert len(stack)==1;return stack[0]
        if n in ('BINPUT','LONG_BINPUT'):memo[x]=stack[-1]
        elif n=='MEMOIZE':memo[len(memo)]=stack[-1]
        elif n in ('BINGET','LONG_BINGET'):stack.append(memo[x])
        elif n=='EMPTY_LIST':stack.append([])
        elif n=='EMPTY_TUPLE':stack.append(())
        elif n=='EMPTY_DICT':stack.append({})
        elif n=='MARK':stack.append(mark)
        elif n=='TUPLE':stack.append(tuple(items()))
        elif n in ('TUPLE1','TUPLE2','TUPLE3'):
            size=int(n[-1]);stack[-size:]=[tuple(stack[-size:])]
        elif n in ('BINUNICODE','SHORT_BINUNICODE','SHORT_BINBYTES','BINBYTES','BININT','BININT1','BININT2','BINFLOAT','GLOBAL'):stack.append(x)
        elif n=='NONE':stack.append(None)
        elif n=='NEWTRUE':stack.append(True)
        elif n=='NEWFALSE':stack.append(False)
        elif n=='STACK_GLOBAL':
            name=stack.pop();stack[-1]=stack[-1]+' '+name
        elif n in ('REDUCE','NEWOBJ'):
            args=stack.pop();kind=stack.pop()
            if kind.endswith(' scalar'):
                arr=numeric(*args);stack.append(None if arr is None else arr[0].item())
            else:stack.append(Record(kind,args))
        elif n=='BUILD':
            obj=stack[-2];obj.state=stack.pop()
            if isinstance(obj.state,dict):obj.update(obj.state)
        elif n=='SETITEMS':
            lst=items();stack[-1].update(zip(lst[::2],lst[1::2]))
        elif n=='SETITEM':
            v=stack.pop();k=stack.pop();stack[-1][k]=v
        elif n=='APPENDS':
            vals=items();stack[-1].extend(vals)
        elif n=='APPEND':
            val=stack.pop();stack[-1].append(val)
        else:raise ValueError(n)
    raise ValueError('incomplete archive')
def objects(mode,key):
    z=zipfile.ZipFile(io.BytesIO(file(UZ,'fitted_sne_real_050126_'+mode+'.npz')))
    a=z.read(key+'.npy');assert a[:8]==b'\x93NUMPY\x01\x00'
    u=read(a[10+int.from_bytes(a[8:10],'little'):])
    assert u.state[1]==(len(u.state[-1]),)
    return u.state[-1]
if __name__=='__main__':
    v=read(raw());print(list(v),list(v['g']),list(v['g']['Ib']))
    for k in ['ibc','ia']:
        x=objects('spec',k);r=x[0]
        print(k,len(x),r.keys(),r['true_class'],r.get('name'),list(r['ibc_fit'].items())[:19])
        print(r['lc'].kind,str(r['lc'].state)[:245])
