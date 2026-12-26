"""Load numerical definitions directly from the installed distribution without broker,
plotting, torch, or SNAPI I/O. No monkey-patching of modeling functions."""
import ast,importlib.metadata as md,sys,os
from pathlib import Path
from base import digest
import pandas as pd, numpy as np
from functools import partial
from typing import Optional,List
from types import SimpleNamespace
import dataclasses
from dataclasses import dataclass,field
from numpy.typing import NDArray
dist_info=md.distribution('superphot-plus')
assert dist_info.version=='0.1.0'
SP=Path(dist_info.locate_file('superphot_plus'))
fingerprints={}
def use(file,*names):
    path=SP/(file+'.py')
    fingerprints[file]=digest(path)
    tree=ast.parse(path.read_bytes())
    tree.body=[s for s in tree.body if isinstance(s,(ast.ClassDef,ast.FunctionDef)) and s.name in names]
    assert {s.name for s in tree.body}==set(names)
    exec(compile(tree,str(path),'exec',flags=0x1000000),globals())
class SamplerPrior:
    def __init__(self,df):self._df=df
class SuperphotSampler:
    def __init__(self,priors):self._priors=priors
def sampler():
    global jnp,numpyro,dist,random,jit,lax,vmap,value_and_grad,ravel_pytree,SVI,Trace_ELBO,SVIState
    import jax.numpy as jnp
    import numpyro, numpyro.distributions as dist
    from jax import random,jit,lax,vmap,value_and_grad
    from jax.flatten_util import ravel_pytree
    from numpyro.infer import SVI,Trace_ELBO
    from numpyro.infer.svi import SVIState
    use('priors/superphot_prior','SuperphotPrior')
    use('priors/generate_prior','generate_priors')
    use('utils','villar_fit_constraint')
    use('samplers/numpyro_sampler','NumpyroSampler','SVISampler','_make_loss_fn','stablish_update','lax_helper_function')
    for band in ['r','g']:fingerprints[band]=digest(SP/f'priors/priors_ZTF_{band}.csv')
    priors=generate_priors(['ZTF_r','ZTF_g'],priors_dir=str(SP/'priors'))
    fit=SVISampler(priors)
    assert fit.num_iter==10000 and fit.step_size==.001
    return fit
def model():
    global lightgbm,EPOCHS,Formatter
    import lightgbm
    EPOCHS=500
    assert 'EPOCHS = 500' in (SP/'constants.py').read_text()
    Formatter=SimpleNamespace
    use('model/metrics','ModelMetrics')
    use('model/classifier','SuperphotClassifier')
    use('model/lightgbm','SuperphotLightGBM')
    return SuperphotLightGBM(SimpleNamespace(target_label=None,prob_threshhold=.5,probs_fn=None))
