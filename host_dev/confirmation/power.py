from confirmation.clear import *
from scipy.stats import binom
from ab import wil
def main():
    register()
    verify(C/'identity')
    cfg=read(C/'CONFIG.json')
    sel=read(C/'selection.json')
    a=pd.read_csv(C/'identity/eligible.csv')
    assert a.year.value_counts().sort_index().index.tolist()==[2024,2025,2026]
    rows=[]
    p,l,h=wil(107,2764)
    for label,n in list(a.year.value_counts().sort_index().items())+[('pool',len(a))]:
        lo,hi=binom.interval(.95,n,p)
        rows.append(dict(period=label,n=n,expected=n*p,lo=n*l,hi=n*h,predict_lo=lo,predict_hi=hi))
    s=sel['discordance']/75
    g=sel['g']*.5/75
    trials=cfg['power_draws']
    wins,losses,_=np.random.default_rng(cfg['power_seed']).multinomial(sum(cfg['primary']),[(s+g)/2,(s-g)/2,1-s],size=trials).T
    hit=((wins>losses)&(2*binom.sf(wins-1,wins+losses,.5)<.05)).sum()
    out=C/'forecast';out.mkdir()
    write(out/'expected.csv',pd.DataFrame(rows))
    save(out/'power.json',dict(arm=sel['best'],trials=trials,hits=hit,estimate_and_MC_CI=wil(hit,trials),
            shrunk_expected_gain=62*g,discordance=s))
    seal(out,labels_used=False)
    print(pd.DataFrame(rows).to_string(index=False),read(out/'power.json'))
if __name__=='__main__':main()
