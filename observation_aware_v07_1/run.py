"""Offline build, clean replay and separate technical seal for OANet 0.7.1."""
import sys,os,subprocess,shutil,tempfile,unittest,uuid,platform,importlib.metadata
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence.common import *
from verify_baseline import verify

OUT=ROOT/'products'
EXCLUDE={'.git','__pycache__','runs','private'}
META={'seal.json','manifest.sha256'}
def files():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file()
          and not EXCLUDE.intersection(p.relative_to(ROOT).parts) and p.name not in META}

def now():return datetime.now(timezone.utc).isoformat()
def call(script,*args):
    subprocess.run([str(SIG),'-I','-B','-X','utf8',str(ROOT/script),*args],check=True)

def pipeline(out,inputs):
    from evidence.registry import registry
    from atlas_lineage import ingest,graph
    from phase_reconstruction import ingest as phot,peak_models,phase_posterior
    from spectral_review import prepare_packets,adjudicate
    from host_adjudication import review
    from dependence import components
    from statistical_review import audit
    from recruitment import ledger,cohort
    from eligibility import gates
    from reports import generate
    print('01 pinned inputs',len(inputs),flush=True)
    need(not out.exists(),'output path occupied')
    registry(out,inputs)
    data,quality=ingest.ingest(out)
    daily=ingest.validate_snapshot(out,data,quality)
    graph.build(out,data)
    print('02–04 native rows and lineage',len(data),flush=True)
    layers,index=phot.ingest(out,data,daily)
    phot.finish(out,layers,index,daily)
    del layers,index,data,quality
    fits=peak_models.models(out,daily)
    phase_posterior.reconstruct(out,fits)
    print('05–07 phase trials',len(fits),flush=True)
    packets=prepare_packets.build(out)
    adjudicate.requests(out,packets)
    groups,disputes=review.build(out)
    records=ledger.registry()
    review.decisions(out,records,groups,disputes)
    print('08–10 blinded packets and host review',len(packets),flush=True)
    graph_hash=components.graph(out,records)
    audit.build(out,graph_hash)
    ledger.build(out,records)
    ds=gates.matrix(out,records,graph_hash,digest(encode(inputs)))
    cohort.build(out,ds)
    generate(out)
    print('11–15 decisions',len(ds),flush=True)

def replay():
    with tempfile.TemporaryDirectory(prefix='oanet071_') as tmp:
        clean=Path(tmp)/'audit'
        for k in files():
            path=Path(k)
            if path.parts[0]=='products' or k in ['verification.json','test_results.json']:continue
            (clean/path).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/k,clean/k)
        env=dict(os.environ,OANET_INPUTS=str(BASE))
        subprocess.run([sys.executable,'-I','-B','-X','utf8',str(clean/'run.py'),'child'],cwd=tmp,env=env,check=True)
        a,b=listing(OUT),listing(clean/'products')
        diff=sorted(k for k in a.keys()|b.keys() if a.get(k)!=b.get(k))
        need(not diff,'different products '+str(diff))
        print('16 clean replay OK',len(a),flush=True)
        return dict(products=len(a),hash=digest(encode(a)),mismatches=diff)

def test():
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test*.py',top_level_dir=str(ROOT))
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    need(result.wasSuccessful() and result.testsRun>=25 and not result.skipped,'test suite')
    return dict(tests=result.testsRun,failed=0,skipped=0,verdict='PASS')

def githead():
    r=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],capture_output=True,text=True)
    return r.stdout.strip() or None

def inventory():
    return ''.join(v+'  '+k+'\n' for k,v in sorted(files().items()))

def check():
    need(inventory()==(ROOT/'manifest.sha256').read_text(encoding='utf8'),'inventory mismatch')
    call('signatures.py','verify')
    print('17–18 verified local seal, no scientific authorization')

def main(mode):
    need(mode in ['build','child','test','replay','seal','verify'],'command')
    run_id=uuid.uuid4().hex
    record=dict(run_id=run_id,release_id=REL,timestamp_utc=now(),command=mode,exit_status=1,
        configuration_hash=digest(encode(listing(ROOT/'config'))),input_manifest_hash=None,output_manifest_hash=None,
        environment_hash=digest(encode([platform.python_version(),BASELINE['dependency_versions'],sha(ROOT/'requirements-signing.txt')])),
        git_commit=githead() if mode!='child' else None)
    try:
        inputs=verify()
        record['input_manifest_hash']=digest(encode(inputs))
        if mode in ('verify','test','replay') and (ROOT/'seal.json').exists():check()
        if mode=='verify':need((ROOT/'seal.json').exists(),'unsigned')
        if mode in ('build','child'):
            need(not (ROOT/'seal.json').exists(),'frozen release')
            pipeline(OUT,inputs)
        if mode in ('test','seal'):result=test()
        if mode in ('replay','seal'):comparison=replay()
        if mode=='seal':
            need(not (ROOT/'seal.json').exists(),'already sealed')
            need(verify()==inputs,'input changed during replay')
            save(ROOT/'test_results.json',result)
            record['output_manifest_hash']=comparison['hash']
            save(ROOT/'verification.json',dict(record,exit_status=0,clean_room=comparison,
                previous_inventory_entries=440,technical='PASS',scientific='WITHHELD',seal='detached local technical signature'))
            text(ROOT/'manifest.sha256',inventory())
            call('signatures.py','seal')
            check()
        record['output_manifest_hash']=digest(encode(listing(OUT)))
        record['exit_status']=0
    finally:
        record['finished_at_utc']=now()
        save(ROOT/'runs'/(run_id+'.json'),record)

if __name__=='__main__':
    main(sys.argv[1])
