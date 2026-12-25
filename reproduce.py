from pathlib import Path
import subprocess
import sys

for module in ['test_study.py','study.py','residual.py']:
    subprocess.run([sys.executable,module],check=True,cwd=Path(__file__).parent)
