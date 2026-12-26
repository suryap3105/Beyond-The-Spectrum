"""Raw day-90 interface. Warnings never remove a protected candidate."""
from extra import HERE,ROOT,pd,np,json
from guard import protect,apply
from auto_infer import Day90,metadata,validate
from early_predict import EarlyCandidate
from extend_features import EMPTY,one
from subtypes import infer,joblib
from spectral_audit import observed_spectrum
from hydrogen import refs
from threadpoolctl import threadpool_limits

def spectral_flags(rec):
    """Diagnostic flags only. A tie does not prefer IIb."""
    return dict(balmer_warning=bool(rec['balmer_IIb_margin']>0),
                spectral_warning=bool(rec['consistent_Ia'] or rec['consistent_IIb']))

class ProtectedDay90:
    def predict(self,visits,info,limits=None,previous_flux=None,host=None,extended_flux=None,
                spectra=None,diagnostics=True):
        """Spectra map event keys to (wavelength, flux, dt_days) observed by day 90.
        Use on new events only. Reference library is restricted to SN names through 2020.
        The default 'selected' is the union of the three main automatic checkpoints.
        """
        with threadpool_limits(limits=1):
            m=metadata(visits,info)
            c={k:validate(a,90) for k,a in visits.items()}
            current=Day90().predict(c,m,limits,previous_flux,host,extended_flux,compare=True)
            early=EarlyCandidate().predict(c,m,limits,previous_flux,host).loc[current.index]
            decision=protect(current,early)
            z=m.z.fillna(m.catalog)
            if diagnostics and z.notna().any():
                x=pd.DataFrame([one(c[k],m.loc[k,['ext0','ext1']].to_numpy(float),z[k],EMPTY)
                                for k in current.index],index=current.index)
                ancillary=infer(x)
                rival=joblib.load(ROOT/'automatic/rival_2024.joblib').predict(x)
                q=apply(current,early,ancillary,rival,json.loads((HERE/'calibration.json').read_text()))
                for k in ['rare_alert','rare_ii_alert','all_alert']:
                    decision[k]=q[k].astype('boolean').where(z.notna())
            decision['selected']=decision.protected
            decision['spectral_status']='missing'
            decision['spectral_warning']=False
            decision['balmer_warning']=False
            if spectra:
                # Pin the reference set used during evaluation, even for new objects.
                roster=pd.read_csv(HERE/'template_names.csv')
                all_refs,all_curves=refs(set())
                keep=all_refs.ref.isin(roster.ref)
                if not all_refs.loc[keep].reset_index(drop=True).equals(roster):
                    raise ValueError('Reference roster changed')
                library=roster,all_curves[keep.to_numpy()]
                for key,(wave,flux,days) in spectra.items():
                    if key not in c or not np.isfinite(days) or not -40<=days<=90:raise ValueError('Invalid spectrum identity or epoch')
                    if not np.isfinite(z[key]):
                        decision.loc[key,'spectral_status']='missing redshift'
                        continue
                    rec=observed_spectrum(wave,flux,z[key],library)
                    if rec is None:
                        decision.loc[key,'spectral_status']='failed quality'
                        continue
                    decision.loc[key,'spectral_status']='measured'
                    for field in ['alpha_pEW','beta_pEW','joint_depth','balmer_IIb_margin','full_Ia_margin']:
                        decision.loc[key,field]=rec[field]
                    for field,flag in spectral_flags(rec).items():
                        decision.loc[key,field]=flag
            warning=decision.spectral_warning|decision.balmer_warning|decision.restored
            for tag in ['rare_ii_alert','all_alert']:
                if tag in decision:warning=warning|decision[tag].fillna(False)
            decision['review']=decision.selected&warning
            return decision

