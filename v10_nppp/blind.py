"""Prepare deidentified spectra and a separate curator manifest. No automatic adjudications."""
from common import *
import io
from matched import windows
def main():
 freeze()
 ref=pd.read_csv(P/'results/spectra.csv')
 u=ref[ref.verified&(ref.truth.ne('Ia')|ref.sub_archive.isin(['iax','91bg','00cx']))].copy()
 u=u.sort_values('mjd').drop_duplicates('oid')
 z=table(out/'deficit45.csv')
 targets=z[z.track.isin(['seek independent spectrum','adjudicate label'])]
 assert set(targets.index).isdisjoint(u.oid)
 records=old('spectrum_records.csv')
 seed=np.random.default_rng(944329)
 codes=iter(seed.permutation(np.arange(100000,999999))[:len(u)+len(targets)])
 flows=[];measurements=[];packet=out/'blind';packet.mkdir(exist_ok=True)
 for o,t in targets.iterrows():
  w=records[records.parent==t.parent]
  flows.append(dict(code=next(codes),oid=o,parent=t.parent,branch=t.branch,role='target',files=0,registry_ids=t.spectra,instruments=' '.join(w.Instrument.unique()),status='awaiting spectrum'))
 for r in u.itertuples():
  code=next(codes);src=P/r.file
  if r.archive=='DR2':
   spec=np.loadtxt(io.BytesIO(gzip.decompress(src.read_bytes())),usecols=(0,1))
  else:
   content=next(iter(json.load(gzip.open(src)).values()))
   j=next(v for v in content['spectra'] if abs(float(v['time'])-r.mjd)<.0001)
   spec=np.asarray([p[:2] for p in j['data']],float)
  spec=spec[np.isfinite(spec).all(1)&(spec[:,0]>0)]
  assert len(spec)>50 and np.isfinite(r.z)
  raw=spec[:,0]/(1+r.z);flux=spec[:,1]
  norm=np.quantile(abs(flux),.9)
  assert norm>0
  path=packet/(str(code)+'.csv')
  pd.DataFrame(dict(rest_angstrom=raw,relative_flux=flux/norm)).to_csv(path,index=False)
  flows.append(dict(code=code,oid=r.oid,parent=r.parent,branch=r.sub_archive if r.truth=='Ia' else r.subtype,role='reference',files=1,
    status='archive identity checked',phase=r.phase,source=r.file,sha256=sha(src),z=r.z))
  # Only the deidentified spectrum is passed into the automatic feature extraction.
  y=pd.read_csv(path)
  v=windows(y.rest_angstrom.to_numpy(),y.relative_flux.to_numpy(),0.)
  measurements.append(dict(code=code,**v))
 a=pd.DataFrame(flows)
 save(a,'curator_key.csv');save(pd.DataFrame(measurements),'control_windows.csv')
 forms=pd.DataFrame(dict(code=sorted(a.code)))
 for k in ['reviewer','H_evidence','He_evidence','Si_evidence','expansion_km_s','velocity_line','phase_days','phase_error','subtype','alternative','ambiguity','confidence','abstain_reason']:forms[k]=''
 forms.to_csv(packet/'review.csv',index=False)
 print(a.groupby(['role','status','branch']).size())
if __name__=='__main__':main()
