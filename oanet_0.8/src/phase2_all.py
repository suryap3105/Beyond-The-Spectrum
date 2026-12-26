from common import *
with run(2,"full"):
    legacy_env={k:v for k,v in os.environ.items() if not k.startswith(("PYTHON","__PY","_PYTHON"))}
    subprocess.run([str(P/".venv-v10/Scripts/python.exe"),"-E","-B","-X","utf8","src/export_legacy.py"],env=legacy_env,check=True)
    for step in ["phase2","selection","ablate","drift_report"]:
        subprocess.run([sys.executable,"-B",f"src/{step}.py"],check=True)
