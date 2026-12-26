"""Calendar planning under an external historical count proxy. No study registration."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from screen import RAW, STOP, save, dump, pd, np
from scipy.stats import gamma, poisson, nbinom
from scipy.special import gammainc

DURATION=(pd.Timestamp("2020-07-16")-pd.Timestamp("2018-06-01")).days/365.25
# Perley et al., Table 1, statistical sample with m < 18.5.
POS=51+17+8
NEG=875+171+15+32
TYPES=["SN Ib","SN Ic","SN Ic-BL","SN Ibn","SN Ib/c"]
FLOORS=np.array([30,30,15,10,15])


def ratios():
    q=pd.read_csv(RAW/"bts_quality.csv",usecols=["peakt","type","peakmag","ZTFID"])
    epoch=q.peakt+57999.5
    assert epoch.lt(STOP).all() and q.ZTFID.is_unique
    year=pd.to_datetime(epoch,origin="1858-11-17",unit="D").dt.year
    d=q[year.between(2019,2025)&q.peakmag.lt(18.5)]
    return pd.crosstab(year.loc[d.index],d.type).reindex(columns=TYPES,fill_value=0)


def predict(count,exposure,floor):
    # Integrate a Poisson count over its Jeffreys-prior Gamma posterior.
    return nbinom.sf(floor-1,count+.5,DURATION/(DURATION+exposure))


def windows(folder):
    folder.mkdir()
    history=ratios()
    counts=history.sum().to_numpy()
    save(folder/"mix_18_5.csv",history.reset_index())
    assert len(history)==7 and np.all(counts>0)
    rows=[]
    # Integrate the common count-rate uncertainty jointly for all five branches.
    size=2048
    latent_rate=gamma.ppf((np.arange(size)+.5)/size,POS+.5,scale=1/DURATION)
    for name,mix in [("protocol_scenario",FLOORS/100),("historical_quality_labels",counts/counts.sum())]:
        for keep in [1.,.75,.5]:
            for years in range(1,31):
                t=years*keep
                floors=gammainc(FLOORS,latent_rate[:,None]*t*mix)
                pos_prob=floors.prod(axis=1).mean()
                cal=predict(NEG,t,1500)*predict(POS,t,1)
                negative=predict(NEG,t,2200)
                rows.append(dict(mix=name,retention=keep,years=years,positive_mean=t*POS/DURATION,
                                 negative_mean=t*NEG/DURATION,calibration_counts=cal,pr_Ibc_180=predict(POS,t,180),
                                 pr_negative_2200=negative,pr_all_positive_floors=pos_prob,
                                 qualification_counts=negative*pos_prob))
    d=pd.DataFrame(rows)
    save(folder/"predictive.csv",d)
    summary=[]
    for (name,retention),g in d.groupby(["mix","retention"]):
        for target in [.90,.95]:
            first=lambda col: int(g.loc[g[col]>=target,"years"].min()) if g[col].max()>=target else None
            summary.append(dict(mix=name,retention=retention,target=target,calibration_years=first("calibration_counts"),
                         qualification_years=first("qualification_counts"),positive_years=first("pr_all_positive_floors"),
                         negative_years=first("pr_negative_2200"),years_to_180=first("pr_Ibc_180")))
    save(folder/"horizons.csv",summary)
    dump(folder/"basis.json",dict(reference="https://arxiv.org/pdf/2009.01242",table=1,years=DURATION,
         positive_count=POS,negative_count=NEG,positive_yearly=POS/DURATION,negative_yearly=NEG/DURATION,
         counts=counts.tolist(),branch_order=TYPES,quantiles=size,registration=False))
    print(counts)
    print(pd.DataFrame(summary).query("target==0.90").to_string(index=False))


if __name__=="__main__":windows(Path(sys.argv[1]))
