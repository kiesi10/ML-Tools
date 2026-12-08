"""Run the full pipeline (scripts 01-07) for one or more configs.

python scripts/run_all.py --config configs/thesis_replication.yaml configs/improved.yaml
python scripts/run_all.py --skip 03          # e.g. skip the (slow) benchmark models
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "01_download_data.py",
    "02_build_features.py",
    "03_baselines.py",
    "04_nn_ensemble.py",
    "05_lpd_analysis.py",
    "06_synthetic_validation.py",
    "07_summarize.py",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--config", nargs="+", default=["configs/thesis_replication.yaml", "configs/improved.yaml"]
    )
    parser.add_argument("--skip", nargs="*", default=[], help="step prefixes to skip, e.g. 03 06")
    args = parser.parse_args()
    for config in args.config:
        for step in STEPS:
            if any(step.startswith(s) for s in args.skip):
                continue
            print(f"\n=== {step}  [{config}] ===", flush=True)
            t0 = time.time()
            subprocess.run([sys.executable, str(HERE / step), "--config", config], check=True)
            print(f"--- {step} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
