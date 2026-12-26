from common import *
with run(0,"phase0-all"):
    for script in ["tests/test_metrics.py","src/phase0.py"]:
        subprocess.run([sys.executable,"-B",script],check=True)
