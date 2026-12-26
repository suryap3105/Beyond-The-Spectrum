"""Shared-memory executor to avoid Windows spawn-path conflicts with the historical v10/study module."""
import runpy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
if __name__=='__main__':
    env=runpy.run_path(str(Path(__file__).resolve().with_name('study.py')))
    env['freeze']()
    env['build']()
    print("Loaded design",env['FULL'],flush=True)
    with ThreadPoolExecutor(2) as w:
        list(w.map(env['run_one'],[(k,-1) for k in range(5)]+[(j%5,j) for j in range(25)]))
    env['forecast_archive']()
