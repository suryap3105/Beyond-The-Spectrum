"""Frozen day-90 gate. Synthetic smoke test separate from the single real calculation."""
from go_common import *
import pandas as pd,numpy as np,joblib
from scipy.special import logit
from threadpoolctl import threadpool_limits
import blind_adapter as ba
os.environ['NUMBA_CACHE_DIR']=str(ROOT/'.temp'/'numba')
sys.path.insert(0,str(R/'runtime'))
D=Q/'extraction'
def physical_fit():
    sys.path.append(str(I))
    from physics import fit_lightcurve
    return fit_lightcurve
def methods():
    env={'np':np,'pd':pd,'DAYS':[90]}
    functions(R/'data.py',['prefix'],env)
    t=code(R/'temporal.py')
    exec(compile(t[t.index('import torch'):t.index('def train(')],'temporal.py','exec'),env)
    functions(R/'temporal.py',['predict'],env)
    torch=env['torch']
    states=[torch.load(R/'run'/('final_'+k+'.pt'),weights_only=True,map_location='cpu') for k in ['baseline','sparse']]
    phy=functions(R/'physical.py',['predict'],{'pd':pd,'np':np})['predict']
    model,cols,_=joblib.load(R/'run/final_90_free.joblib')
    return env['predict'],states,phy,model,cols
def gate(m,c,x,card,methods_):
    pred,states,phy,model,cols=methods_
    assert cols==list(x)==card['features']
    yes=m.n.gt(0)
    out=pd.DataFrame(index=m.index)
    out['physical']=np.nan
    ok=m.status.eq('fit')
    if ok.any():out.loc[ok,'physical']=phy(model,x[ok]).score
    assert out.physical.notna().equals(ok)
    for tag,state in zip(['baseline','sparse'],states):
        out[tag]=np.nan
        if yes.any():
            t=pred(state,m.loc[yes,['survey','zp','ext0','ext1']],c).xs(90,level='horizon')
            assert t.index.equals(m.index[yes])
            out.loc[yes,tag]=t.Ibc.to_numpy()
    out['admit']=False
    q=out[yes]
    out.loc[yes,'admit']=ba.gate(q.physical,q.baseline,q['sparse'],card['gate']['blind_day90'])
    return out
def smoke(card,func):
    f=physical_fit()
    a=ba.episode([[59000+i*3,i%2,(4-abs(i-3))*25+40,2] for i in range(7)])
    inputs=ba.status(a,[.1,.07],27.5,f,card['features'])
    assert inputs[0]=='fit'
    m=pd.DataFrame([dict(survey='ZTF',zp=27.5,ext0=.1,ext1=.07,n=len(a),status='fit')],index=['synthetic'])
    x=pd.DataFrame([inputs[2]],index=m.index)
    y=gate(m,{'synthetic':a},x,card,func)
    assert np.isfinite(y[['physical','baseline','sparse']]).all().all()
    print('Synthetic feature mapping and both paths verified',flush=True)
def run(card,func):
    passed=verify(D)
    assert passed['complete_foreground'] and not passed['labels']
    p=pd.read_parquet(D/'parents.parquet')
    assert p.index.tolist()==manifest()[0]
    w=pd.read_parquet(D/'detections.parquet')
    c={p.index[i]:g[['mjd','band','flux','sigma']].to_numpy(float) for i,g in w.groupby('idx')}
    assert len(c)==int((p.n>0).sum())
    A.mkdir()
    save(A/'start.json',dict(**stamp(),labels=False))
    fit=physical_fit()
    rows={}
    status=[]; peak=[]
    for j,(k,r) in enumerate(p.iterrows()):
        st,mag,x=ba.status(c.get(k,[]),[r.ext0,r.ext1],27.5,fit,card['features'])
        if x is not None:rows[k]=x
        status.append(st);peak.append(mag)
        if j%125==0:print('Processed',j,flush=True)
    x=pd.DataFrame.from_dict(rows,orient='index').reindex(index=p.index,columns=card['features'])
    x.to_parquet(A/'physical.parquet')
    p['status']=status;p['peak']=peak
    p.to_parquet(A/'support.parquet')
    margins=gate(p,c,x,card,func)
    margins.to_parquet(A/'admission.parquet')
    n=len(p); fitn=int(p.status.eq('fit').sum()); adm=int(margins.admit.sum())
    check=ba.stage1_check(n,fitn,adm)
    quality=dict(**read(D/'quality.json'),**check,fit=fitn,admit=adm,fit_rate=interval(fitn,n),admit_rate=interval(adm,n),
                 support=p.status.value_counts().to_dict(),eligible_physical=int((margins.admit&p.status.eq('fit')).sum()),
                 eligible_published=int((margins.admit&p.bands.eq(2)).sum()))
    save(A/'quality.json',quality)
    seal(A,labels=False,extraction=sha(D/'receipt.json'),rates_pass=check['rates_pass'])
    print(json.dumps(quality,indent=2),flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['smoke'],['stage1'])
    card=frozen()
    models=methods()
    with threadpool_limits(limits=1):
        if sys.argv[1]=='smoke':smoke(card,models)
        else:run(card,models)
