"""No direct data path. This subprocess receives photometry only from its caller."""
from native import predict
import contextlib,sys,pandas as pd
if __name__=="__main__":
    data=pd.read_csv(sys.stdin.buffer,dtype={"pid":str},float_precision="round_trip")
    with contextlib.redirect_stdout(sys.stderr):
        a=predict(data)
    sys.stdout.buffer.write(a.to_csv(index=True,float_format="%.17g",lineterminator="\n").encode())
