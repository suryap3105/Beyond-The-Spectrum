from pathlib import Path as P
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,csv,subprocess,sys
def h(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def hashset(files):return ''.join(h(f)+'  '+f.as_posix()+'\n' for f in files)
def read(f):return P(f).read_text(encoding='utf8')
def write(f,t):P(f).write_text(t,encoding='utf8')
release=P('release')
paths=sorted(p for p in release.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in str(p))
write(release/'SHA256SUMS.txt',''.join(h(f)+'  '+f.relative_to(release).as_posix()+'\n' for f in paths))
subprocess.run([sys.executable,'-B','code/check_release.py'],cwd='release',check=True)
with ZipFile('Research_release.zip','w',ZIP_DEFLATED,compresslevel=9) as z:
 for p in paths+[release/'SHA256SUMS.txt']:z.write(p,p.as_posix())
from package import sources
files=sources()+[p for p in P('evidence').iterdir() if p.is_file()]+list(map(P,['figures/data.csv','PDF_CHECK.json','REBUILD_CHECK.json','Ranking.pdf','Supplement.pdf','IEEE_Access_source.zip','number_trace.csv','REFERENCE_CHECK.md','BUILD.md','bibliography.py','displays.py','panels.py','trace.py','revision_trace.py','pdf_check.py','compare.py','verify.py','venue.py','astronomy_computing/Astronomy_Computing.pdf','Astronomy_Computing_source.zip','release/results/sensitivity.csv','release/results/subset.csv','release/results/fit.json','release/results/diagnostics.json']))+list(P('reference_records').glob('*.json'))
write('fingerprints.json',json.dumps({f.as_posix():h(f)for f in files},indent=1))
run=subprocess.run([sys.executable,'-B','verify.py','--workspace'],stdout=subprocess.PIPE,text=True)
print(run.stdout);run.check_returncode()
write('VERIFICATION.txt',run.stdout)
with ZipFile('Verification_kit.zip','w',ZIP_DEFLATED,compresslevel=9)as z:
 for p in files+list(map(P,['fingerprints.json','VERIFICATION.txt','EDITOR_NOTES.md','REVIEW_RESPONSE.md'])):z.write(p,p.as_posix())
with ZipFile('Verification_kit.zip') as z:z.extractall('.tmp/audit')
subprocess.run([sys.executable,'-B','verify.py'],cwd='.tmp/audit',check=True)
outputs=list(map(P,['Ranking.pdf','Supplement.pdf','IEEE_Access_source.zip','astronomy_computing/Astronomy_Computing.pdf','Astronomy_Computing_source.zip','Research_release.zip','Verification_kit.zip','number_trace.csv','REFERENCE_CHECK.md','EDITOR_NOTES.md','REVIEW_RESPONSE.md','VERIFICATION.txt']))
write('SHA256SUMS.txt',hashset(outputs))
print('Total deliverables',sum(f.stat().st_size for f in outputs))
