import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
TEST_SALT = "test-only-salt-not-for-production-use-0123456789"
os.environ["FRP_PII_SALT"] = TEST_SALT          # tests always use their own key, never the real one
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from frp import config  # noqa: E402

config.PII_SALT = TEST_SALT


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


@pytest.fixture(scope="session")
def registry(tmp_path_factory, trained_model_dir):
    """A throwaway MLflow registry (SQLite + local artifacts) with the test model as production."""
    from mlflow.tracking import MlflowClient

    from frp import registry as reg
    from frp.audit import AuditTrail
    d = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{(d / 'mlflow.db').as_posix()}"
    MlflowClient(uri).create_experiment("test-exp", artifact_location=(d / "artifacts").as_uri())
    _, result = trained_model_dir
    version = reg.log_training_run(result, "synthetic test data", tracking_uri=uri, reports_dir=None,
                                   experiment="test-exp")
    promo_audit = AuditTrail(d / "promotions.db")
    reg.promote(version, "test setup", tracking_uri=uri, audit=promo_audit)
    return {"uri": uri, "version": version, "dir": d, "promo_audit": promo_audit, "result": result}


def pytest_configure(config):
    # shap repeats a notice that LightGBM binary output is one array per class; frp.explain handles both forms.
    config.addinivalue_line("filterwarnings", "ignore:LightGBM binary classifier with TreeExplainer:UserWarning")
    # deprecation notices raised inside Evidently's own dependencies (numpy.core, litestar), not by this project
    config.addinivalue_line("filterwarnings", "ignore::DeprecationWarning:evidently.*")
    config.addinivalue_line("filterwarnings", "ignore::DeprecationWarning:litestar.*")
