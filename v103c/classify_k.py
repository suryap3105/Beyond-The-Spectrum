"""Produce immutable raw scores. No model uses the calibration, operating threshold or test parents."""
import core_k as K
from core_k import *
def freeze():
    for f in [R,F,L,M]:f.mkdir(parents=True,exist_ok=True)
    for m in ['design','forecast']:C.verify(D/(m+'_seal.json'))
    seal=R/'design_seal.json'
    if not seal.exists():
        prev=[D/'features.npz',D/'development.npz',D/'external_screen.csv',D/'external_labels.csv',D/'external.joblib',
              U/'curves.joblib',U/'limits.joblib',U/'day30.npz',A/'joint_parents.csv',A/'parents.csv',PRE/'reproduction.json',
              *sorted((D/'rotations').glob('rot*.npz')),*sorted((U/'rotations').glob('rot*.npz'))]
        C.lock(seal,[P/'core_k.py',P/'classify_k.py',P/'design.json',*prev])
    print('Design',C.verify(seal))
def train_set(rep):
    if rep<5 or rep in [30,31]:return VIEW
    return MAIN_V
def predict(rep,stage):
    dest=L/f'{stage}{rep:02}.npz'
    stamp=B.sha(R/'design_seal.json')
    if dest.exists():
        with np.load(dest) as b:assert b['stamp'].item()==stamp
        return
    s=K.roles(rep);tr=s['train'];ix=s['test']
    # Unique support for each inner role. Preserve repeated IDs in the scoring indices.
    pos=np.unique(np.r_[s['cal2'],s['cut2'],ix,np.arange(N,len(K.ids)) if rep<5 else np.array([],int)])
    assert not set(pos)&set(tr)
    values={};code=seed(rep)
    for key in train_set(rep):
        if stage=='pool':
            model=E.fit_one(key,tr,code)
            v=infer(key,model,K.features[key][pos])
            values[key]=v
            if rep<5:
                joblib.dump(model,M/f'pool_{key}_{rep}.joblib',compress=1)
                if key!='model_peak':
                    with np.load(D/'rotations'/f'rot{rep:02}.npz') as b:
                        assert np.allclose(v[np.searchsorted(pos,ix)],b['raw_'+key],rtol=0,atol=1.e-9),key
            if rep<32 and key!='model_peak':
                with np.load(D/'rotations'/f'rot{rep:02}.npz') as b:
                    if key in b:
                        j=np.r_[s['cal'],s['cut'],ix];raw=v[np.searchsorted(pos,j)]
                        par=T.calibrate(raw,K.y[j],K.q[j],len(s['cal']),len(s['cut']),0)
                        assert np.allclose(score(raw[-len(ix):],par),b[key],rtol=0,atol=1e-9),(key,rep)
        else:
            if key not in MAIN_V:continue
            out=np.full((len(pos),6),np.nan)
            for flag in (0,1):
                t=tr[K.binary[tr]==flag];mask=K.binary[pos]==flag
                assert len(set(K.y[t]))==3
                model=E.fit_one(key,t,code)
                out[mask]=infer(key,model,K.features[key][pos[mask]])
                if rep<5:joblib.dump(model,M/f'split{flag}_{key}_{rep}.joblib',compress=1)
            assert np.isfinite(out).all()
            values[key]=out
            if rep<5 and key=='gr_peak':
                other='explicit'
                K.features[other]=np.column_stack([K.features[key],K.binary,K.cell==0,K.cell==1,K.cell==2,
                       np.log1p(K.ledger.nights),np.log1p(K.ledger.n_pairs),K.ledger.span]).astype('f4')
                cl=E.fit_one(other,tr,code)
                values['explicit']=infer(other,cl,K.features[other][pos])
                joblib.dump(cl,M/f'explicit_{rep}.joblib',compress=1)
    temp=dest.with_suffix('.part.npz')
    np.savez_compressed(temp,pos=pos,stamp=stamp,**s,**values)
    temp.replace(dest)
    print(stage,rep,'test',len(ix),flush=True)
def run(stage):
    seal=R/(stage+'_seal.json')
    if seal.exists():C.verify(seal);return
    order=[0,1,2,3,4,30,31,*range(5,30),*range(32,42)]
    with ThreadPoolExecutor(2) as w:list(w.map(lambda i:predict(i,stage),order))
    files=[R/'design_seal.json',*[L/f'{stage}{r:02}.npz' for r in range(42)]]
    files.extend([f for f in sorted(M.glob('*.joblib')) if f.name.startswith('pool_')==(stage=='pool')])
    C.lock(seal,files);print('Raw score lock',stage,C.verify(seal),flush=True)
if __name__=='__main__':
    freeze();K.init()
    dump(K.ledger,'coverage')
    print(pd.crosstab(K.ledger.cell.iloc[:N],K.h.truth.values))
    run('pool');run('split')
