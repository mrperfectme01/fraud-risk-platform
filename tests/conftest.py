import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("FRP_PII_SALT", "test-salt")

from frp import config  # noqa: E402

config.PII_SALT = "test-salt"


@pytest.fixture(scope="session")
def synthetic_df():
    from frp.data_sources import generate_synthetic_paysim
    from frp.privacy import pseudonymise_series
    df = generate_synthetic_paysim(80_000, fraud_rate=0.01, seed=7)
    df["nameOrig"] = pseudonymise_series(df["nameOrig"])
    df["nameDest"] = pseudonymise_series(df["nameDest"])
    return df


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory, synthetic_df):
    from frp.train_fraud import train
    d = tmp_path_factory.mktemp("model")
    result = train(synthetic_df, model_dir=d, verbose=False)
    return d, result
