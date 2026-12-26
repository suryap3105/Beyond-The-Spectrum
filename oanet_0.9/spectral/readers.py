"""Private numerical review copies, never included in the manuscript archive."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from io import StringIO
import csv,secrets,hashlib,json
import pandas as pd,numpy as np
from spectral.compare import inventory,OUT,ROOT
private=ROOT/'output'/'private_review'
def build():
    private.mkdir(exist_ok=True)
    sources={}
    for row,x,y in inventory():
        if not row['duplicate_of']:sources.setdefault(row['parent'],[]).append((row,x,y))
    assert len(sources)==21
    key=private/'coordinator_only.csv'
    if key.exists():
        codes=pd.read_csv(key).set_index('parent')
    else:
        names=sorted(sources)
        codes=pd.DataFrame(index=pd.Index(names,name='parent'))
        for reader in ['A','B']:
            ids=[secrets.token_hex(5).upper() for k in names]
            assert len(set(ids))==len(names)
            codes[reader]=ids
        codes.to_csv(key)
    for reader in ['A','B']:
        form=StringIO()
        writer=csv.writer(form)
        writer.writerow(['case','type_or_uncertain','confidence','diagnostic_lines','quality_limits','competing_types','reviewer','institution','reviewed_utc','independence_declaration'])
        paths=[];brief=[]
        for n in codes.sort_values(reader).index:
            k=codes.loc[n,reader];obs=sorted(sources[n],key=lambda r:r[0]['date'])
            writer.writerow([k]+['']*9)
            for i,(r,x,y) in enumerate(obs):
                buf=StringIO()
                np.savetxt(buf,np.column_stack([x,y/np.median(abs(y))]),delimiter=',',header='observed_A,relative_flux',comments='',fmt='%.12g')
                path='spectra/'+k+f'_{i+1}.csv'
                paths.append((path,buf.getvalue()))
                delta=(pd.Timestamp(r['date'])-pd.Timestamp(obs[0][0]['date'])).total_seconds()/86400
                brief.append([k,path,r['redshift'],round(delta,3),r['band']])
        readme="""# Independent spectrum reading

Local working copy. Do not circulate before a rights check. Inspect each object alone. Do not consult registry labels, survey ranks, other readers or the coordinator key. Every exposure has observed wavelength in angstroms and flux divided by its own median absolute value. Blank and invalid flux bins were dropped. Treat gaps, atmospheric bands, host light and unknown extinction explicitly. Report any limitations of missing uncertainties and resolution. Relative days are in the observer frame.

The redshift is an archive estimate. Mark the type uncertain if it depends materially on redshift. Give a subtype where justified and state the alternatives and features behind the decision. Distinguish IIb, Ib, Ic, broad-lined Ic and ambiguous Ib/c. Do not force a choice. Record any prior familiarity or participation in the classification. Sign and date only your own assessment. These cases are targeted and cannot estimate population accuracy.
"""
        idx=pd.DataFrame(brief,columns=['case','file','archive_z','relative_day','band']).to_csv(index=False)
        dest=private/f'reader_{reader}.zip'
        with ZipFile(dest,'w',ZIP_DEFLATED) as z:
            for filename,content in paths+[('instructions.md',readme),('index.csv',idx),('review.csv',form.getvalue())]:
                z.writestr(filename,content)
        with ZipFile(dest) as z:
            assert len(z.namelist())==35 and z.testzip() is None
            external='\n'.join([k+z.read(k).decode('utf8') for k in z.namelist()])
            assert not any(n in external for n in sources)
            assert 'OANet' not in external and 'Villar' not in external and 'ZTF' not in external
    assert set(codes.A).isdisjoint(codes.B)
    (private/'README.md').write_text("""# Coordinator notes

Neither review has been performed. Keep the key separate from both reader packets. These numerical working copies remain private and separate from the analysis bundle pending source permissions. Even masked spectra and redshifts may be recognizable. Record prior familiarity. If authorized for review, obtain separate decisions from qualified readers who did not assign the study labels. Check identity, independence, signatures, dated reasoning and competing labels before a separate arbitration of disagreements. Keep abstentions. Analyse both the reported and adjudicated labels with a preserved change log. The historical cohort cannot support fresh prospective confirmation.
""",encoding='utf8')
    print('Two private packets verified, 21 masked objects and 32 spectra each.')
if __name__=='__main__':build()
