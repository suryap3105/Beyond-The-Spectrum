"""Post-lock D error localization using actual models. No changes to any threshold."""
from base_e import *
def run():
    C.check('predictions')
    a=C.dload('observations');h=C.dload('verified').loc[a.index]
    x=U.read(D/'results/features.npz');p=U.read(D/'results/calls.npz')
    assert np.array_equal(a.index,p['ids']) and np.array_equal(a.index,x['ids'])
    rows=[]
    for k in range(5):
        f=joblib.load(U.M/f'fit{k:02}.joblib')['models'][0]
        with np.load(U.F/f'fold{k:02}.npz') as pack:
            cuts=dict(zip(pack['keys'],pack['cutoffs']))
        for m in ('ordinary','guard','full'):
            i=C.MODES.index(m);mask=(x['fold']==k)&h.class_ok.values&~a.quality.values
            xx=x['x'][i,mask];zz=x['z'][i,mask]
            raw=G.G.heads(f,xx,zz,False);cond=f['cond'].predict_proba(xx)[:,1];peak=f['peak_pair'].predict_proba(zz)[:,1]
            for pol in C.POLS:
                post=p[pol][i,mask]
                assert (post[:,3]>=0).all()
                for j,o in enumerate(a.index[mask]):
                    r=raw[pol][j];z=post[j]
                    rows.append(dict(object_id=o,parent=a.at[o,'parent'],truth=h.at[o,'truth'],schedule=m,head=pol,fold=k,
                        cond=cond[j],peak=peak[j],raw_Ia=r[0],raw_II=r[1],raw_Ibc=r[2],raw_pair=r[2]/(r[2]+r[0]),
                        calibrated_Ia=z[0],calibrated_II=z[1],calibrated_Ibc=z[2],cut=cuts[pol],decision=z[3],margin=z[2]-cuts[pol],
                        raw_top=int(r.argmax()),calibrated_top=int(z[:3].argmax()),closed=cuts[pol]>1))
    t=pd.DataFrame(rows);assert len(t)==44*3*2
    t.to_csv(R/'D_trace.csv',index=False)
    print(t.query("truth=='Ibc' and schedule=='guard'")[['parent','head','cond','peak','raw_Ia','raw_II','raw_Ibc','calibrated_Ibc','cut']].round(4).to_string(index=False))
    print(t[t.truth=='Ibc'].groupby(['schedule','head'])[['raw_top','calibrated_top','closed']].sum())
if __name__=='__main__':run()
