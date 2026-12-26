"""Derived shape contrasts per joint draw, with missing values outside measured phase support."""
import numpy as np
from v98_features import NAMES


def add_shape(a):
    def value(k):return a[...,NAMES.index(k)]
    result=[]
    with np.errstate(invalid="ignore",divide="ignore"):
        for b in "gr":
            rel={d:value(f"{b}_relative_{d}") for d in [-15,-10,-5,0,5,10,15,20,30,45,60]}
            mag={d:np.where(f>0,-2.5*np.log10(f),np.nan) for d,f in rel.items()}
            # First supported pre-peak upward crossing on this coarse phase grid.
            crossings=[]
            for level in (.1,.9):
                t=np.full(a.shape[:-1],np.nan)
                for lo,hi in [(-15,-10),(-10,-5),(-5,0)]:
                    f,g=rel[lo],rel[hi]
                    crossed=(f<=level)&(g>=level)&(g>f)&~np.isfinite(t)
                    t=np.where(crossed,lo+(hi-lo)*(level-f)/(g-f),t)
                crossings.append(t)
            left=value(b+"_rise_half");right=value(b+"_fall_half")
            plateau=(mag[45]-mag[15])/30
            flat=np.where(np.isfinite(plateau),np.abs(plateau)<.012,np.nan)
            valid=np.isfinite(flat).sum(axis=-1,keepdims=True)
            plateau_probability=np.divide(np.nansum(flat,axis=-1,keepdims=True),valid,out=np.full_like(valid,np.nan,dtype=float),where=valid>=3)
            tail50=(2*rel[45]+rel[60])/3
            result.extend([crossings[1]-crossings[0],(right-left)/(right+left),
                      (rel[-15]-2*rel[-10]+rel[-5])/25,(2*rel[0]-rel[-5]-rel[5])/25,
                      np.minimum(rel[-15]-rel[-10],rel[-5]-rel[-10]),
                      rel[20]-(rel[10]+rel[30])/2,mag[15]-mag[0],mag[30]-mag[0],
                      np.where(tail50>0,-2.5*np.log10(tail50)-mag[0],np.nan),
                      (mag[60]-mag[45])/15-plateau,np.broadcast_to(plateau_probability,flat.shape)])
        result.extend([value("g_FWHM")-value("r_FWHM"),(value("colour_slope_15_30")-value("colour_slope_0_15"))/15])
    return np.concatenate([a,np.stack(result,axis=-1).astype(np.float32)],axis=-1)
