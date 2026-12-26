from package import *
items=list(json.load(open('fingerprints.json')))+['fingerprints.json','AUDIT.md','EDITOR_NOTES.md','REVIEW_RESPONSE.md','OUTLINE.md','VERIFICATION.txt']
zipit('Verification_kit.zip',items)
with ZipFile('Verification_kit.zip')as z:
 assert z.testzip()is None
 assert all(z.read(k)==Path(k).read_bytes() for k in items)
 z.extractall('.tmp/kit')
public=['Ranking.pdf','IEEE_Access_source.zip','Supplement.pdf']
delivery=public+['Verification_kit.zip','number_trace.csv','REFERENCE_CHECK.md','REVIEW_RESPONSE.md','EDITOR_NOTES.md','OUTLINE.md','VERIFICATION.txt']
print('publication files',sum(Path(k).stat().st_size for k in public),'bytes')
print('total delivery',sum(Path(k).stat().st_size for k in delivery),'bytes')
assert sum(Path(k).stat().st_size for k in delivery)<40000000
import hashlib
Path('SHA256SUMS.txt').write_text('\n'.join(hashlib.sha256(Path(k).read_bytes()).hexdigest()+'  '+k for k in delivery)+'\n')
