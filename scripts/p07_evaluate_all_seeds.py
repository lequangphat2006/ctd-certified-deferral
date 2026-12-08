import os
import glob
import subprocess
import sys

logits_dir = "logits/goemotions/deberta-v3-base/"
files = sorted(glob.glob(os.path.join(logits_dir, "*.npz")))

if not files:
    print("No .npz files found! Check the path.")
    sys.exit(1)

print(f"Found {len(files)} seeds. Starting evaluation...\n")

for f in files:
    print("==================================================")
    print(f"EVALUATING: {f}")
    print("==================================================")
    # Call P0.7 script for each file
    subprocess.run([sys.executable, "scripts/p07_feasibility.py", "--logits", f])
    print("\n")

print("ALL 10 SEEDS COMPLETED!")