"""Produce reproducible source and audit bundles, excluding private spectra and reviewer identity keys."""
import os,sys,subprocess,hashlib
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from tempfile import TemporaryDirectory
from shutil import copyfile

R=Path(__file__).resolve().parents[1]
O=R/'output'
source=R/'spectral'
def sha(b):return hashlib.sha256(b).hexdigest()

def pack(dest,files):
    sums={k:sha(v) for k,v in sorted(files.items())}
    files['SHA256SUMS.txt']=''.join(v+'  '+k+'\n' for k,v in sums.items()).encode()
    with ZipFile(dest,'w') as z:
        for path,data in sorted(files.items()):
            assert not Path(path).is_absolute() and '..' not in Path(path).parts
            assert 'private_review' not in path and not path.endswith(('.parquet','.dat','.hdf5','.npz','.zip','.jsonl'))
            home=str(Path.home())
            assert not any(token.encode() in data for token in (home,Path.home().as_posix())),path
            info=ZipInfo(path,date_time=(2026,12,21,0,0,0))
            info.compress_type=ZIP_DEFLATED
            z.writestr(info,data)
    with ZipFile(dest) as z:
        assert not z.testzip()
        assert all(sha(z.read(k))==h for k,h in sums.items())
    print(dest.name,len(files),dest.stat().st_size)
def main():
    outfile=O/'pdf/oanet09_revised.pdf'
    art={'oanet09_revised.tex':(source/'oanet09_revised.tex').read_bytes(),'nir.pdf':(R/'tmp/nir.pdf').read_bytes()}
    for f in ['seasons.tex','ablations.tex','effects.pdf','transfer.pdf','reliability.pdf']:
        art[f]=(R/'paper'/f).read_bytes()
    dest=O/'OANet09_revised_source.zip'
    pack(dest,art)
    data={'START_HERE.md':b"""# OANet 0.9 internal research study

1. [Read the eight-page manuscript](output/pdf/oanet09_revised.pdf)
2. [Inspect cases and spectral profiles offline](output/revision/index.html)
3. [Review the 23 concerns](spectral/REVIEW_RESPONSE.md)
4. [Check source provenance and reproduction](spectral/README.md)
5. [Explore all held-out cases](output/explain/index.html)
6. [Read the internal review](audit/REVIEW.md) and [reproduction guide](audit/README.md)
7. [Interpret all 29 case flags](audit/HEURISTICS.md) and [inspect the cutoff comparisons](output/explain/contrasts.csv)

Private working copy for scientific review. All 29 catalogue hits have a matching report. Seven have corroborating evidence under the follow-up criteria. No independent spectral adjudication or statistical approval has been received. Raw third-party inputs, the MNRAS class and the masked reader packets are excluded. This private copy includes normalized light curves and derived evidence. Do not distribute without permissions. The root protocol and results preserve the original study. Under output/revision the exploratory additions are separate. Run python -B spectral/verify.py with pypdf installed to check the unpacked archive.
"""}
    paths=[*[p for p in source.glob('*') if p.suffix in {'.md','.py','.csv','.tpl','.tex','.txt'}],
          *[p for p in (O/'revision').glob('*') if p.suffix in {'.csv','.html'}],outfile,R/'tmp/nir.pdf',
          O/'explain/replay.json', *[p for p in (O/'explain').glob('*') if p.suffix in {'.csv','.html'}],
          *[p for p in (R/'audit').glob('*') if p.suffix in {'.md','.py','.tpl','.txt','.csv'}],
          R/'tests/test_audit.py',R/'tests/test_explorer.cjs',R/'confirmation/oanet09_cases.tex',
          R/'TRANSFER.md',R/'reproduce.py',R/'figures.py',R/'labels.py',R/'typeset.py',
          R/'output/replay.json',R/'output/detection_replay.json',R/'output/case_checks.json',
          R/'confirmation/interpretations.csv',
          *[R/'results'/k for k in ('targeted_audit.csv','evidence.csv','adapted_predictions.csv','records.csv','sources.csv','flow.csv','counts.csv','adapted.csv','calibration.csv','adapted_ci.csv','labels.csv','influence.csv','cells_ATLAS.csv','cells_ZTF.csv','cells_Transfer.csv')],
          *[R/'data'/k for k in ('tns_listings.csv','additional_positions.csv','literature.csv')],
          *[R/'paper'/f for f in art if f not in ('oanet09_revised.tex','nir.pdf','SHA256SUMS.txt')],
          *[R/f for f in ('PROTOCOL.md','SOURCES.md','DESIGN.md','requirements.txt','cohorts.py','features.py','fits.py','models.py','villar.py','evaluate.py','transfer.py','sensitivity.py','check.py','tests/test_methods.py')],
          *[O/f for f in ('all_cases.csv','case_records.csv','checks.json','case_bounds.csv','case_intervals.csv')],
          *[R/'results'/f for f in ('parents.csv','predictions.csv','intervals.csv','decisions.csv','standardized.csv','fits_base.csv','fits_thin.csv','label_sensitivity.csv','subtypes.csv','metrics.csv','adaptation.csv','period.csv','alternatives.csv','stress.csv','flip_stress.csv','month_clusters.csv')]]
    for f in paths:
        if f.is_dir():continue
        k=f.relative_to(R).as_posix()
        assert k not in data
        data[k]=f.read_bytes()
    review=O/'OANet09_revised_study.zip'
    pack(review,data)
    with TemporaryDirectory(dir=R/'tmp') as tmp,ZipFile(review) as z:
        z.extractall(tmp)
        subprocess.run([sys.executable,'-B','-X','utf8','audit/replay.py'],cwd=tmp,check=True)
        subprocess.run(['node','tests/test_explorer.cjs'],cwd=tmp,check=True)
    (O/'revision.sha256').write_text(''.join(sha(p.read_bytes())+'  '+p.relative_to(O).as_posix()+'\n' for p in [outfile,review,dest,O/'revision/index.html',O/'explain/index.html']),encoding='utf8')
if __name__=='__main__':main()
