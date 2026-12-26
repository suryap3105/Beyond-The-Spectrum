"""Upper witness via directed arithmetic. Floats and exp/log library functions are not trusted."""
from decimal import Decimal as D, Context, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
from collections import Counter

U=Context(prec=80,rounding=ROUND_CEILING,Emax=999999999,Emin=-999999999)
L=Context(prec=80,rounding=ROUND_FLOOR,Emax=999999999,Emin=-999999999)
P=F(32,1410)
LIMIT=D("0.004999999999")
def ratio(f,ctx=U):
    return ctx.divide(D(f.numerator),D(f.denominator))
def power(x,n,ctx=U):
    if type(n)!=int or n<0 or x<0:raise ValueError("positive bases and natural exponents only")
    out=D(1)
    while n:
        if n&1:out=ctx.multiply(out,x)
        n//=2
        if n:x=ctx.multiply(x,x)
    return out
def exp_upper(y):
    # At z <= 1/8 the remaining series from degree 41 is bounded by twice the first omitted term.
    y=F(ratio(y))  # upward compression before the series keeps huge partitions inexpensive
    z=abs(y);m=0
    while z>F(1,8):
        z/=2;m+=1
    term=total=F(1)
    for k in range(1,41):
        term*=z/k;total+=term
    high=total+2*term*z/41
    return power(ratio(high if y>=0 else 1/total),2**m)

def precompute(sizes,x,mu):
    x=D(x);mu=F(mu)
    if not x.is_finite() or not D(0)<x<D(1) or not 0<=mu<=100:raise ValueError("invalid multipliers")
    product=D(1);weight=F(0)
    for b,count in sorted(Counter(sizes).items()):
        # q maximizes the product factor with an upward-rounded x**b, itself a pointwise majorant.
        r=F(max(power(x,b),D("1e-75")))  # relax tiny factors upward
        if r==1:raise ArithmeticError("insufficient resolution")
        q=max(F(0),min(F(1),1/(1-r)-1/(mu*b))) if mu else F(0)
        product=U.multiply(product,power(ratio(1-q+q*r),count))
        weight+=b*count*q
    return U.multiply(product,exp_upper(mu*(weight-sum(sizes)*P)))
def bound(base,x,k):
    if type(k)!=int or k<1:raise ValueError("invalid rank")
    return U.divide(base,power(D(x),k-1,L))
