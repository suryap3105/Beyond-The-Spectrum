"""Use the pinned CLI and NGSF core with isolated paths for supplemental data."""
import os,sys,shutil,json,zipfile
from pathlib import Path
from .measure import OUT,D,S,select,sources,targets,digest,np,threadpool_limits
import pandas as pd

def run(mode):
    from repair import spectra,ngsf
    from spectral import sage as engine
    root=Path.cwd()
    out=(D/mode).resolve()
    out.mkdir(exist_ok=True)
    rows=list(select(sources()))
    def batch():
        for r,x,y in rows:
            yield dict(r,redshift=float(r["redshift"]),band="optical"),x,y
    print(len(rows),mode,"inputs",flush=True)
    assert not any("sn"+p==n.lower() for n in pd.read_csv(S/"sage_references.csv").reference for p,_,_ in targets())
    if mode=="sage":
        from importlib import import_module
        (out/"sagework").mkdir(exist_ok=True)
        engine.OUT=out
        engine.D=out
        shutil.copyfile(Path("tmp/templates-v1.2.5.zip"),out/"templates-v1.2.5.zip")
        shutil.copytree(Path("tmp/sage_templates"),out/"sage_templates",dirs_exist_ok=True)
        sys.path.insert(0,str((root/"tmp/sagepkgs").resolve()))
        os.environ.update(SNID_SAGE_TEMPLATE_DIR=str(out/"sage_templates"),MPLBACKEND="Agg",
                          MPLCONFIGDIR=str(out/"mpl"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        cli=import_module("snid_sage.interfaces.cli.main")
        original=cli.main
        def limited():
            sys.argv[sys.argv.index("--workers")+1]="3"
            return original()
        cli.main=limited
        engine.inventory=batch
        sys.argv=["sage"]
        try:
            engine.main()
        except SystemExit as exc:
            if exc.code:
                raise
        finally:
            os.chdir(root)
        df=pd.read_csv(out/"sagework/out/batch_results.csv",dtype={"file":str})
        assert set(df.file)=={r["spec"] for r,x,y in rows} and df.file.is_unique
        df.drop(columns=["path"]).to_csv(OUT/"supplemental_sage.csv",index=False,lineterminator="\n")
    elif mode=="ngsf":
        with zipfile.ZipFile("tmp/repair_sources/bank.zip") as bank:
            files="\n".join(bank.namelist()).lower()
            assert not any(p in files for p,_,_ in targets())
        for r,x,y in rows:
            np.savetxt(out/(r["spec"]+".dat"),np.c_[x,y],fmt="%.12g")
        ngsf.S=out
        ngsf.TMP=out
        ngsf.four=[p for p,_,_ in targets()]
        ngsf.inventory=batch
        ngsf.main()
        assert json.loads((out/"ngsf_config.json").read_bytes())==json.loads((S/"ngsf_config.json").read_bytes())
        data=pd.read_csv(out/"ngsf.csv",dtype={"spec":str})
        print("abstained",sorted({r["spec"] for r,x,y in rows}-set(data.spec)))
        data.to_csv(OUT/"supplemental_ngsf.csv",index=False,lineterminator="\n")
    else:
        raise ValueError(mode)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(sys.argv[1])
