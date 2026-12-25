"""Regenerate the base study and evaluation suite from any working directory."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    for folder in ("data", "results", "evals/results"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    for module in ("study", "residual", "evals.evaluate", "unittest"):
        print(f"Running {module}", flush=True)
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
