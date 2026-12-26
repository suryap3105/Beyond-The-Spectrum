"""Offline reproduction with archived inputs. Signatures are verified separately and never regenerated."""
from core6 import *
import tempfile,argparse
sys.path[:0]=[str(D/k) for k in ("hosts","dependence","recruitment","spectra","photometry","decisions","statistics","tests")]
import associations,graph6,build_photo,analyze,acquire,benchmark6,build_db,coverage_report

def run(full=False):
    check()
    with tempfile.TemporaryDirectory() as temp:
        t=Path(temp)
        build_identity(t);benchmark6.replay(t)
        norm,groups=build_photo.process(t)
        analyze.process(t)
        reg=associations.run(t)
        # Graph consumes the literal CSV representation shared with independent consumers.
        graph6.run(t,reg,rows(t/"photometry/photometry_normalized.csv.gz"),rows(t/"photometry/observation_groups.csv.gz"))
        acquire.run(t)
        build_db.build(t,t)
        if full:coverage_report.run(t/"statistics/certified")
        checks={p.relative_to(t).as_posix():sha(p)==sha(D/p.relative_to(t)) for p in t.rglob("*") if p.is_file()}
        require(all(checks.values()),str([k for k,v in checks.items() if not v]))
        print("Reproduced",len(checks),"files",dict(Counter(k.split("/")[0] for k in checks)))
if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("--full",action="store_true")
    run(arg.parse_args().full)
