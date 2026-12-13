"""Fetch source datasets.

  python -m frp.download --bank            # UCI Bank Marketing (public, no login)
  python -m frp.download --paysim          # PaySim via Kaggle API (needs ~/.kaggle/kaggle.json)
  python -m frp.download --synthetic 500000
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import config
from .data_sources import find_paysim_raw, generate_synthetic_paysim

UCI_BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
KAGGLE_PAYSIM = "ealaxi/paysim1"


def _find_in_zip(zf: zipfile.ZipFile, name: str) -> bytes | None:
    for info in zf.infolist():
        if info.filename.endswith(name):
            return zf.read(info)
        if info.filename.endswith(".zip"):
            found = _find_in_zip(zipfile.ZipFile(io.BytesIO(zf.read(info))), name)
            if found:
                return found
    return None


def download_bank() -> None:
    if config.BANK_RAW.exists():
        print(f"[bank] already present: {config.BANK_RAW}")
        return
    print(f"[bank] downloading {UCI_BANK_URL}")
    req = urllib.request.Request(UCI_BANK_URL, headers={"User-Agent": "frp-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        payload = r.read()
    data = _find_in_zip(zipfile.ZipFile(io.BytesIO(payload)), "bank-full.csv")
    if data is None:
        raise RuntimeError("bank-full.csv not found in UCI archive")
    config.BANK_RAW.write_bytes(data)
    print(f"[bank] saved {config.BANK_RAW} ({data.count(b'\n') - 1:,} rows)")


def download_paysim() -> None:
    if find_paysim_raw():
        print(f"[paysim] already present: {find_paysim_raw()}")
        return
    venv_kaggle = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    kaggle = str(venv_kaggle) if venv_kaggle.exists() else shutil.which("kaggle")
    if not kaggle:
        sys.exit(
            "[paysim] Kaggle CLI not found. Either:\n"
            "  1) pip install kaggle, put your API token at %USERPROFILE%\\.kaggle\\kaggle.json, rerun; or\n"
            "  2) download https://www.kaggle.com/datasets/ealaxi/paysim1 manually and place the CSV\n"
            f"     (PS_20174392719_1491204439457_log.csv) in {config.DATA_RAW}")
    subprocess.run([kaggle, "datasets", "download", "-d", KAGGLE_PAYSIM, "-p", str(config.DATA_RAW),
                    "--unzip"], check=True)
    print(f"[paysim] saved to {find_paysim_raw()}")


def make_synthetic(rows: int) -> None:
    df = generate_synthetic_paysim(rows)
    df.to_csv(config.PAYSIM_SYNTHETIC, index=False)
    print(f"[synthetic] {len(df):,} rows, {int(df.isFraud.sum()):,} fraud -> {config.PAYSIM_SYNTHETIC}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="store_true")
    ap.add_argument("--paysim", action="store_true")
    ap.add_argument("--synthetic", type=int, metavar="ROWS")
    a = ap.parse_args()
    config.ensure_dirs()
    if not (a.bank or a.paysim or a.synthetic):
        a.bank = a.paysim = True
    if a.bank:
        download_bank()
    if a.synthetic:
        make_synthetic(a.synthetic)
    if a.paysim:
        download_paysim()


if __name__ == "__main__":
    main()
