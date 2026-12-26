"""Independent rational reference with exact small enumeration and truncated polynomial convolution."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from math import comb
def enumerate_tail(blocks,risks,k):
    if len(blocks)!=len(risks) or len(blocks)>18:raise ValueError("small vectors only")
    total=F(0)
    for row in product((0,1),repeat=len(blocks)):
        if sum(b*j for b,j in zip(blocks,row))>=k:continue
        w=F(1)
        for j,p in zip(row,risks):w*=p if j else 1-p
        total+=w
    return total
def discrete(blocks,risks,k):
    if k<1 or len(blocks)!=len(risks) or not all(isinstance(p,F) and 0<=p<=1 for p in risks):
        raise ValueError("invalid discrete case")
    poly=[1];den=1
    for (b,p),m in Counter(zip(blocks,risks)).items():
        x,y=p.numerator,p.denominator
        den*=y**m
        a=[comb(m,j)*x**j*(y-x)**(m-j) for j in range(min(m,(k-1)//b)+1)]
        out=[0]*min(k,len(poly)+b*(len(a)-1))
        for j,z in enumerate(a):
            if not z:continue
            for i,w in enumerate(poly[:k-b*j]):out[i+b*j]+=w*z
        poly=out
    return F(sum(poly),den)
def allocation(blocks,kind):
    p=F(32,1410)
    if kind=="equal":return [p]*len(blocks)
    if kind=="mixed":
        norm=sum(b*b for b in blocks)
        return [p*sum(blocks)*b/norm for b in blocks]
    which={"large":max,"small":min}[kind](blocks)
    q=p*sum(blocks)/sum(b for b in blocks if b==which)
    if q>1:raise ValueError("insufficient active mass")
    return [q if b==which else F(0) for b in blocks]
