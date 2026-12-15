"""Reproduce every number, table and figure of the paper with one command.

    python run_all.py                       # full KuaiRand-1K run (logs in data/raw/, ~10 min)
    python run_all.py --sample              # smoke test on data/sample/ (~1 min, no download)
    python run_all.py --figures-only        # rebuild figures from data/processed/ only

Steps (each writes the file named on the right):
  1. src/main.py          main model + guardrails      -> outputs/results_full.json, outputs/run.log
  2. src/process_data.py  Table II, paired bootstrap    -> data/processed/*.csv, README table
  3. src/robustness.py    Table III, AME, E-value       -> outputs/robustness_full.json, data/processed/robustness_table.csv
  4. src/visualize.py     README figures                -> reports/figures/*.pdf|png
  5. src/make_paper_figs.py  paper Fig. 2               -> paper/figures/fig_results.pdf|png
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(args):
    print(f"\n>>> {' '.join(args)}", flush=True)
    t = time.time()
    env = {**os.environ, "PYTHONUTF8": "1"}  # Windows consoles: print non-ASCII table text safely
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)
    print(f"<<< done in {time.time() - t:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", action="store_true", help="use configs/config_sample.yaml")
    ap.add_argument("--figures-only", action="store_true", help="skip steps that need raw data")
    a = ap.parse_args()
    cfg = "configs/config_sample.yaml" if a.sample else "configs/config.yaml"
    if a.sample:
        run(["src/main.py", "--config", cfg])
        return
    if not a.figures_only:
        missing = [p for p in ("log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv",
                               "log_random_4_22_to_5_08_1k.csv") if not (ROOT / "data/raw" / p).exists()]
        if missing:
            sys.exit(f"Missing raw files in data/raw/: {missing}. See README, 'Running on the full dataset'.")
        run(["src/main.py", "--config", cfg])
        run(["src/process_data.py", "--config", cfg, "--update-readme"])
        run(["src/robustness.py", "--config", cfg])
    run(["src/visualize.py", "--config", cfg])
    run(["src/make_paper_figs.py", ".", "paper/figures"])
    print("\nAll steps finished. Compare outputs/*.json with Tables II-III of paper/paper_final.pdf.")


if __name__ == "__main__":
    main()
