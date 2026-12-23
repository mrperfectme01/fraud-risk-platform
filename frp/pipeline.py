"""End-to-end pipeline.

  python -m frp.pipeline                      # real PaySim in data/raw (paysim.csv or PS_*.csv)
  python -m frp.pipeline --synthetic 500000   # no Kaggle account: PaySim-schema synthetic data
  python -m frp.pipeline --steps train_fraud,powerbi
"""
from __future__ import annotations

import argparse
import sys
import time

from . import config, explain, powerbi_export, propensity, readme_results, sql_profile, train_fraud
from .data_sources import find_paysim_raw
from .download import download_bank, make_synthetic
from .prepare import prepare_bank, prepare_paysim

STEPS = ["prepare", "profile", "train_fraud", "explain", "train_propensity", "powerbi", "readme"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, metavar="ROWS",
                    help="generate and use PaySim-schema synthetic data instead of the Kaggle file")
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma list from {STEPS}")
    a = ap.parse_args()
    steps = [s.strip() for s in a.steps.split(",")]
    config.ensure_dirs()

    t0 = time.time()
    if "prepare" in steps:
        if a.synthetic:
            make_synthetic(a.synthetic)
            prepare_paysim(config.PAYSIM_SYNTHETIC, f"SYNTHETIC PaySim-schema data ({a.synthetic:,} rows)")
        else:
            raw = find_paysim_raw()
            if raw is None:
                sys.exit(f"PaySim not found in {config.DATA_RAW}. Run `python -m frp.download --paysim` "
                         "or use `--synthetic 500000`.")
            prepare_paysim(raw, "PaySim (Kaggle: ealaxi/paysim1)")
        download_bank()
        prepare_bank()
    if "profile" in steps:
        sql_profile.run()
    if "train_fraud" in steps:
        train_fraud.run()
    if "explain" in steps:
        explain.run()
    if "train_propensity" in steps:
        propensity.run()
    if "powerbi" in steps:
        powerbi_export.run()
    if "readme" in steps:
        readme_results.update_readme()
    print(f"\nPipeline finished in {time.time() - t0:.0f}s. Next: python -m frp.api")


if __name__ == "__main__":
    main()
