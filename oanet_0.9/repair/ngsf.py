"""Call published NGSF 0.0.2 numerical core on arrays loaded from WISeREP.
Avoid POSIX paths and phase suffix assumptions in the original CLI.
"""
from repair.spectra import *
from io import BytesIO
from scipy.stats import binned_statistic
import warnings

def main():
    cfg=dict(object_to_fit='',saving_results_path='',use_exact_z=1,z_exact=0,z_range_begin=0,z_range_end=0,z_int=0,
        mask_galaxy_lines=1,mask_telluric=1,epoch_low=0,epoch_high=0,minimum_overlap=.7,Alam_high=.4,
        Alam_low=-.4,Alam_interval=.4,temp_sn_tr=[],temp_gal_tr=[],resolution=10,upper_lam=7600,lower_lam=4100,
        error_spectrum='sg',show_plot=0,how_many_plots=0)
    sys.argv=['ngsf',json.dumps(cfg)]
    sys.path[:0]=[str(P('tmp/repair_deps').resolve()),str(c.D/'sagepkgs')]
    from NGSF import SF_functions as sf
    from NGSF.Header_Binnings import mask_lines_bank
    cfg.update(bank_sha256=sha(D/'bank.zip'),version='0.0.2',redshift='per file at archive z',
               lam='4100 to 7600 Angstrom observed frame, step 10',phase='unavailable, ignore parsed suffix')
    (S/'ngsf_config.json').write_text(json.dumps(cfg,indent=2))
    sn,gal={},{}
    with zipfile.ZipFile(D/'bank.zip') as bank:
        for path in sorted(bank.namelist()):
            if not path.startswith('bank/binnings/10A/') or path.endswith('/') or '/.' in path:continue
            name=path.split('10A/')[-1]
            if any(s in name for s in ['info','photometry','wiserep_spectra']):continue
            a=np.loadtxt(BytesIO(bank.read(path)),usecols=[0,1])
            if name.startswith('gal/'):gal[name]=a
            else:
                assert not any(n in name for n in four)
                sn[name]=mask_lines_bank(a)
    print(len(sn),len(gal))
    alam={k:sf.Alam(a[:,0]) for k,a in sn.items()}
    lam=np.arange(4100.,7601.,10)
    result=[]
    for r,x,y in inventory():
        if r['duplicate_of'] or r['band']!='optical':continue
        z,sp=r['redshift'],r['spec']
        # Bin dense spectra, interpolate coarse ones at instrumental resolution.
        if np.median(np.diff(x))<5:
            val=binned_statistic(x,y,statistic='mean',bins=np.arange(4095.,7610.,10))[0]
        else:val=np.interp(lam,x,y,left=np.nan,right=np.nan)
        val/=np.nanmedian(val)
        keep=sf.mask_gal_lines(np.c_[lam,val],z)[:,0]
        val[~np.isin(lam,keep)|((lam>=7594)&(lam<=7680))]=np.nan
        choices=[]
        for av in [-.4,0.,.4]:
            tab,_=sf.core(val,z,av,list(sn),sn,list(gal),gal,alam,lam,10,12,kind='sg',
                          original=str(TMP/(sp+'.dat')),minimum_overlap=.7)
            choices.append(tab.to_pandas())
        df=pd.concat(choices).sort_values('CHI2/dof2').drop_duplicates('SN')
        df=df[np.isfinite(df['CHI2/dof2'])].head(10).copy()
        for col in ['SN','GALAXY']:df[col]=df[col].str.decode('utf8')
        df=df.drop(columns=['Phase','Band','SPECTRUM'])
        df['parent'],df['spec']=r['parent'],sp
        df['rank']=range(1,len(df)+1)
        print(sp,df.SN.iloc[0] if len(df) else 'abstain',flush=True)
        result.append(df)
    pd.concat(result).to_csv(S/'ngsf.csv',index=False)
if __name__=='__main__':main()
