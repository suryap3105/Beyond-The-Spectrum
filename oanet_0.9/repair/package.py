"""Private distribution with member-level SHA-256 validation in separate fresh folders."""
from pathlib import Path as P
import json,subprocess,zipfile,sys,tempfile
from repair.freeze import sha
BASE='OANet09_scientific_repair'
OUT=P('output')
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
def main():
    revision=git('rev-parse','HEAD')
    original=json.loads(P('verification/v2/inputs.json').read_text())
    assert git('rev-parse','oanet-0.9-internal-audit-1^{commit}')==original['start']
    assert all(sha(f)==h for f,h in original['files'].items())
    tracked=[f for f in git('ls-files').splitlines() if not f.startswith('output/'+BASE)]
    assert all(not k.startswith(('tmp/','.venv','output/private_review/')) for k in tracked)
    full=sorted(set(tracked+['data/detections.parquet','data/views.parquet','data/scores.parquet']+
               [p.as_posix() for p in P('models/research_v2').rglob('*.joblib')]+['models/research_v2/conditions.parquet']))
    source=[f for f in tracked if P(f).suffix in {'.py','.tpl','.js','.cjs','.md','.txt'} and not f.startswith(('verification/','output/','paper/','confirmation/')) or f in
         ['verification/v2/inputs.json','verification/v2/experiments.json','audit/spectral_reconciliation/external_hashes.json','models/research_v2/configuration.json','audit/spectral_reconciliation/ngsf_config.json','spectral/targets.csv']]
    required=['audit/'+f+'.md' for f in ['FINAL_SCIENTIFIC_AUDIT','SPECTRAL_RECONCILIATION','FOUR_DISPUTED_CASES','ROBUSTNESS_AND_MULTIPLICITY','LIMITATIONS','FINAL_DECISION']]
    required+=['models/research_v2/'+f+'.md' for f in ['MODEL_DEVELOPMENT','SPARSE_COVERAGE_REPORT','TEMPORAL_GENERALIZATION','SELECTION_BIAS_REPORT','CALIBRATION_REPORT','OPERATIONAL_DISCOVERY_REPORT']]
    required+=['quantum/research_v2/QUANTUM_COMPARISON.md','repair/README.md','repair/replay.py','repair/classify.py','repair/quantum.py','verification/v2/experiments.json']
    manifest=dict(source_commit=revision,base=original['start'],branch=git('branch','--show-current'),scope='private technical review only',
        omitted='Third-party raw spectral archives, paper inputs from external publishers, template banks, environments, reader packets, old ZIPs and Git bundles.',packages={})
    receipts=[]
    for suffix,files in [('_source',source),('',full)]:
        name=BASE+suffix+'.zip'
        dest=OUT/name
        hashes={f:sha(f) for f in files}
        assert set(required)<=set(files)
        if not suffix:
            replay=json.loads(P('verification/v2/reproduction.json').read_text())['matched']
            assert all(hashes[f]==h for f,h in replay.items())
        with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for f in files:z.write(f,f)
            z.writestr('SHA256SUMS.txt',''.join(f'{h}  {k}\n' for k,h in hashes.items()))
        check=P(tempfile.mkdtemp(prefix='verify_',dir='tmp'))
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None
            assert len(z.namelist())==len(set(z.namelist()))==len(files)+1
            assert all((check/f).resolve().is_relative_to(check.resolve()) for f in z.namelist())
            z.extractall(check)
        assert all(sha(check/f)==h for f,h in hashes.items())
        if not suffix:
            subprocess.run(['node','repair/test_compare.cjs'],cwd=check,check=True)
            subprocess.run([sys.executable,'-B','-X','utf8','audit/replay.py'],cwd=check,check=True)
            subprocess.run([sys.executable,'-B','-X','utf8','-m','repair.replay','tmp/portable','stage','evidence'],cwd=check,check=True)
            assert sha(check/'tmp/portable/audit/spectral_reconciliation/object_evidence.csv')==sha('audit/spectral_reconciliation/object_evidence.csv')
        manifest['packages'][name]=dict(sha256=sha(dest),bytes=dest.stat().st_size,member_count=len(files)+1,
            crc='passed',fresh_extraction='all member hashes passed',members=hashes,
            checks='source presence and integrity' if suffix else 'extended explorer, historical unit and integration suite, 311 arithmetic checks, portable evidence reconstruction')
        receipts.append(dest)
        print('Verified',name,len(files)+1,'members',flush=True)
    dest=OUT/(BASE+'_manifest.json')
    dest.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    sums=OUT/(BASE+'_SHA256SUMS.txt')
    sums.write_text(''.join(sha(f)+'  '+f.name+'\n' for f in [*receipts,dest]))
    for line in sums.read_text().splitlines():
        h,f=line.split('  ')
        assert h==sha(OUT/f)
if __name__=='__main__':main()
