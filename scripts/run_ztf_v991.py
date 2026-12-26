"""Offline reproduction and qualification of the PHASE-ZTF V9.9.1 experiment."""
import argparse
import os
from pathlib import Path
from shutil import copytree

from run_ztf_v98 import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["replay","verify","acquire","study"])
    p.add_argument("--output", type=Path, default=Path("results/phase_v991"))
    args = p.parse_args()
    dest = args.output.resolve()
    default = Path("results/phase_v991").resolve()
    if dest != default and dest.exists() and any(dest.iterdir()) and args.stage=="replay":
        raise ValueError("Use an empty destination for an independent replay")
    if args.stage == "replay" and dest == default:
        raise ValueError("Specify a fresh --output directory to retain the published study")
    os.environ["PHASE_V991_OUTPUT"] = str(args.output)
    if args.stage == "verify":
        return run("v991_verify.py","check")
    if (dest/"verification.json").exists():
        raise ValueError("The study is sealed. Use replay with a fresh output directory.")
    if args.stage == "acquire":
        return run("v991_acquire.py")
    if args.stage == "replay":
        run("v991_verify.py","source")
        # Public acquisition snapshots are input to the offline replay.
        copytree(default/"acquisition",dest/"acquisition",dirs_exist_ok=True)
    for script in ("v991_acquire","v991_fit","v991_intake","v991_information",
                   "v991_diagnostics","v991_select","v991_retrospective"):
        run(script+".py")
    run("v991_verify.py","finish")


if __name__ == "__main__":
    main()
