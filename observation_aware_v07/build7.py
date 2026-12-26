"""Offline generator. Read only frozen inputs. The default operation compares regenerated files."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base7 import *
import tempfile,platform,sqlite3
import numpy,scipy,pandas,sklearn,astropy
import spectral7,priority7,recruit7,photometry7,graph7,engine7,challenge7

def build(out,prior_dir):
    need(__debug__,'assertions')
    versions=dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,numpy=numpy.__version__,scipy=scipy.__version__,
        astropy=astropy.__version__,pandas=pandas.__version__,sklearn=sklearn.__version__)
    need(read(D/'versions.json')==versions,'environment '+str(versions))
    need(sha(I/'frozen.zip')=='2c77cb3f9272be905cc99e6afed717487df1406b1b8f6ca62911dad6003e6628','archive')
    v=prior(prior_dir)
    for r in read(v/'identity/v06_census.json'):
        for s in r['source_records']:need(sha(prior_dir/s['path'])==s['sha256'],'upstream source')
    print('Frozen evidence verified',flush=True)
    packets=spectral7.build(v,out)
    fresh=priority7.build(out)
    print('Spectra checked',flush=True)
    tier,q=recruit7.build(v,out)
    products=photometry7.build(v,out,tier)
    graph=graph7.build(v,out,tier,products)
    import case7
    case7.build(out)
    challenge7.build(v,out)
    print('Cohort and challenge suite checked',flush=True)
    count=engine7.build(v,out,packets,q,graph)
    table(out/'audit/acquisition.csv',claims())
    dump(out/'audit/inventory.json',dict(version='0.7',baseline=OLD,claims=count,prior_parents=len(read(out/'identity/census.json')),
         historical_labels=len(rows(out/'identity/historical_labels.csv')),lead_count=len(q),graph_hash=graph['graph_hash'],
         review_packets=len(packets),priority_spectra=len([x for x in fresh if x['object'] in TIER]),
         native_measurements=len(rows(out/'photometry/observations.csv')),host_proposals=len(rows(v/'hosts/candidates.csv')),
         challenges=len(rows(out/'statistics/counterexamples/cases.csv')),authorized=0,training=False,qualification='WITHHELD',V11='closed'))
    need(count==11124 and len(rows(out/'eligibility/decisions.csv'))==725 and not any(r['eligible']=='True'for r in rows(out/'eligibility/decisions.csv')),'invalid inventory')
    return snapshot(out)
if __name__=='__main__':
    args=sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'fresh';src=Path(tmp)/'inputs'
        files=build(out,src)
        if args==['publish']:
            need(not any((D/name).exists() for name in files),'already present')
            for k in files:put(D/k,(out/k).read_bytes())
            dump(D/'generated.json',files)
        elif args==['refresh']:
            need(not (D/'signatures/snapshot.json').exists() and not (D/'manifest.json').exists(),'sealed')
            previous=read(D/'generated.json')
            need(previous.keys()<=files.keys() and all(sha(D/k)==d for k,d in previous.items()),'unexpected draft edit')
            for k,d in files.items():
                if k not in previous:put(D/k,(out/k).read_bytes())
                elif d!=previous[k]:(D/k).write_bytes((out/k).read_bytes())
            (D/'generated.json').write_bytes(enc(files)+b'\n')
        elif args and args[0]=='export' and len(args)==2:
            dest=Path(args[1]);need(not dest.exists(),'existing destination')
            dump(dest,files)
        else:
            old=read(D/'generated.json')
            need(files==old,'changed '+str(sorted(k for k in set(files)|set(old) if files.get(k)!=old.get(k))))
            for k in files:need(sha(D/k)==files[k],k)
        print(len(files),'derived files',digest(files))
