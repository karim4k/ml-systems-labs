"""Run the whole project baseline with one command, from the repo root:  python project\\src\\run_all.py"""
import subprocess
import sys

for step in ("ingest", "validate", "preprocess", "train_baseline"):
    print(f"\n========== {step} ==========", flush=True)
    subprocess.run([sys.executable, f"project/src/{step}.py"], check=True)
