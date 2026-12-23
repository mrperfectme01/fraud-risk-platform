"""Central configuration. Every path and tunable lives here; most can be overridden by env vars."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("FRP_ROOT", Path(__file__).resolve().parents[1]))

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audit"
REPORTS = ROOT / "reports"
POWERBI_DATA = ROOT / "powerbi" / "data"
SQL_DIR = ROOT / "sql"

# Raw inputs
PAYSIM_RAW = DATA_RAW / "paysim.csv"                # real Kaggle file (renamed or auto-detected PS_*.csv)
PAYSIM_SYNTHETIC = DATA_RAW / "paysim_synthetic.csv"
BANK_RAW = DATA_RAW / "bank-full.csv"               # UCI Bank Marketing, 45,211 rows

# Processed (pseudonymised) outputs
PAYSIM_MASKED = DATA_PROCESSED / "paysim_masked.parquet"
PAYSIM_META = DATA_PROCESSED / "paysim_meta.json"
BANK_MASKED = DATA_PROCESSED / "bank_masked.parquet"
PAYMENTS_DB = DATA_PROCESSED / "payments.db"
FRAUD_TEST_SCORED = DATA_PROCESSED / "fraud_test_scored.parquet"
LEADS_SCORED = DATA_PROCESSED / "leads_scored.parquet"

MODEL_DIR = Path(os.environ.get("FRP_MODEL_DIR", ROOT / "models"))
AUDIT_DB = Path(os.environ.get("FRP_AUDIT_DB", AUDIT_DIR / "decision_audit.db"))

# Privacy: keyed pseudonymisation (HMAC-SHA256). Set a real secret outside dev.
DEV_SALT = "dev-only-salt-change-me"
PII_SALT = os.environ.get("FRP_PII_SALT", DEV_SALT)

# Fraud model: false-positive budgets (share of legitimate transactions we accept to challenge)
FPR_BUDGET_STEP_UP = float(os.environ.get("FRP_FPR_STEP_UP", 0.01))   # 1% of legit get step-up auth
FPR_BUDGET_BLOCK = float(os.environ.get("FRP_FPR_BLOCK", 0.001))      # 0.1% of legit get blocked

# Rule-based control limits (amounts in dataset currency units, read as INR for illustration)
HIGH_VALUE_LIMIT = 5_000_000
DAILY_CUMULATIVE_LIMIT = 10_000_000
VELOCITY_SOFT = 5     # outflows from one customer in one hour -> step-up
VELOCITY_HARD = 10    # -> block
DRAIN_RATIO = 0.95

RANDOM_STATE = 42

# MLflow tracking server and model registry. The service loads the version with PROD_ALIAS.
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT = os.environ.get("FRP_MLFLOW_EXPERIMENT", "fraud-risk")
MODEL_NAME = os.environ.get("FRP_MODEL_NAME", "fraud-risk-lgbm")
PROD_ALIAS = "production"   # MLflow aliases replace the deprecated "Production" stage

# LightGBM production model. Trees stop early on validation log-loss (weighted like training).
LGBM_PARAMS = dict(n_estimators=2000, learning_rate=0.1, num_leaves=63, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   random_state=RANDOM_STATE, verbose=-1)
LGBM_EARLY_STOPPING_ROUNDS = 50
# Class-imbalance candidates for scale_pos_weight: "1", "sqrt" (sqrt of legit:fraud) or "ratio".
# The one with the best validation recall at the block budget is used.
IMBALANCE_CANDIDATES = ("1", "sqrt", "ratio")


def ensure_dirs() -> None:
    for d in (DATA_RAW, DATA_PROCESSED, AUDIT_DIR, REPORTS, POWERBI_DATA, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
