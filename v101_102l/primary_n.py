"""Readable diagnostics on the prespecified training arms."""
from base_n import *
def run():
    h,y,sp,ref=data();p=h[sp];t=y[sp]
    tab=np.load(D/'augment.npz');results=[]
    for name in tab.files[1:]:
        w=tab[name]
        results.append(dict(name=name,**metrics(t,w)))
    print(pd.DataFrame(results)[['name','TP','FP','AP','low','macro_F1','loss','ECE']].round(5).to_string(index=False),flush=True)
    r=csv('realism');print(r[r.model=='sed'].groupby(['view','label'])[['snr','bright','colour','rate']].mean().round(4))
    v=csv('support');print(v.groupby('seed')[['Ia','II','Ibc']].median())
if __name__=='__main__':run()
