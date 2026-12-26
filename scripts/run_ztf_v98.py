"""Reproduce the V9.8 workflow from a checkout or extracted cumulative review."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def run(script,*args):
    env=os.environ.copy()
    env["PYTHONPATH"]=os.pathsep.join(str(ROOT/p) for p in (".","scripts","runs/superphot-plus-source/src","runs/parsnip-source","runs/avocado-source"))
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUTF8="1")
    subprocess.run([sys.executable,str(ROOT/"scripts"/script),*args],cwd=ROOT,env=env,check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["baseline","acquire","prepare","fit","qualify","verify","package","predict"])
    parser.add_argument("args",nargs=argparse.REMAINDER)
    opt=parser.parse_args()
    if opt.stage=="baseline":
        run("v98_protocol.py");run("v98_frontier.py");run("verify_ztf_v98.py","historical")
    elif opt.stage=="acquire":
        run("v98_acquire.py","roster","alerts","forced");run("v98_packets.py")
    elif opt.stage=="prepare":
        run("v98_curves.py","data","ssl");run("v98_hosts.py");run("v98_forced.py")
        run("v98_bank.py","A","B","C");run("v98_legacy.py");run("v98_posterior.py",*opt.args)
        run("v98_superphot.py","literal","released");run("v98_reference.py")
    elif opt.stage=="fit":
        run("v98_encoder.py")
        for group in ("base","forced","host","legacy","sp","ssl","objectives"):run("v98_fit.py",group)
    elif opt.stage=="qualify":
        run("v98_seal.py")
        run("verify_ztf_v98.py","replay")
        run("v98_score.py","open","score")
        run("v98_diagnostics.py")
        run("v98_report.py")
    elif opt.stage=="verify":
        run("verify_ztf_v98.py","historical")
        run("verify_ztf_v98.py","replay","raw")
    elif opt.stage=="package":
        run("package_ztf_v98.py")
        run("v98_offline.py")
    else:run("predict_ztf_v98.py",*opt.args)


if __name__=="__main__":main()
