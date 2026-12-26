"""Second implementation. Evaluate the same sealed witnesses by log sums at 112 digits."""
from collections import Counter
from decimal import Decimal as D,localcontext

CUT=D('0.004999999999')
def independent(sizes,n,x,mu,unresolved=0,independent=True):
    if type(n)!=int or type(unresolved)!=int or unresolved<0 or not sizes or any(type(b)!=int or b<1 for b in sizes) or sum(sizes)+unresolved!=n:
        raise ValueError('partition')
    if independent is not True or unresolved or not 1500<=n<=100000:
        return 0,None
    with localcontext() as ctx:
        ctx.prec=112
        a,m=D(x),D(mu)
        if not 0<a<1 or m<=0: raise ValueError('witness')
        slope=-a.ln()
        intercept=-m*n*32/1410
        for size,count in Counter(sizes).items():
            r=max(D('1e-75'),a**size)
            u=m*size
            if u<=1-r:
                term=D(0)
            elif u*r>=1-r:
                term=u+r.ln()
            else:
                # Stationary log factor. Evaluate directly without a rounded q.
                term=((1-r)/u).ln()+u/(1-r)-1
            intercept+=count*term
        k=min((n+1)//100,max(0,int(((CUT.ln()-intercept)/slope).to_integral_value(rounding='ROUND_FLOOR'))+1))
        return k,(intercept+(max(1,k)-1)*slope).exp()
