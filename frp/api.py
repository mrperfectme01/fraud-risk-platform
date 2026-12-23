"""FastAPI service for real-time allow / step-up / block decisions.

  python -m frp.api                       # serves on http://127.0.0.1:8000 (docs at /docs)

Startup fails unless FRP_PII_SALT is set (fail closed) and the MLflow registry has a model version
with the `production` alias; that version is the one served.

  POST /v1/score           score one transaction (PaySim schema) -> decision + controls fired +
                           top-3 SHAP reason codes (step-up / block only) + audit receipt
  GET  /v1/controls        control catalogue with RBI Master Direction mapping
  GET  /v1/audit/verify    re-verify the whole hash chain
  POST /v1/audit/anchor    publish the current head hash outside the database
  GET  /health             liveness + served model version and thresholds
"""
from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from . import __version__, config
from .controls import catalogue
from .privacy import require_salt
from .registry import load_bundle
from .scoring import FraudScorer, validate


def create_app(tracking_uri: str | None = None, audit_db=None, model_name: str = config.MODEL_NAME,
               alias: str = config.PROD_ALIAS) -> FastAPI:
    require_salt()
    bundle = load_bundle(tracking_uri or config.MLFLOW_TRACKING_URI, model_name, alias)
    scorer = FraudScorer(bundle, audit_db)
    app = FastAPI(title="Fraud Risk Decision API", version=__version__)
    app.state.scorer = scorer

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": bundle.model_version, "model_run_id": bundle.run_id,
                "model_sha": bundle.model_sha,
                "thresholds": bundle.thresholds, "fpr_budgets": bundle.fpr_budgets}

    @app.post("/v1/score")
    async def score(request: Request):
        try:
            txn = await request.json()
        except ValueError:
            txn = None
        errors = validate(txn)
        if errors:
            return JSONResponse({"error": "invalid transaction", "details": errors}, status_code=400)
        return await run_in_threadpool(scorer.score, txn)   # model + SQLite audit write are blocking

    @app.get("/v1/controls")
    def controls():
        return catalogue()

    @app.get("/v1/audit/verify")
    def audit_verify():
        res = scorer.audit.verify()
        return JSONResponse(res, status_code=200 if res["valid"] else 409)

    @app.post("/v1/audit/anchor")
    def audit_anchor():
        return scorer.audit.anchor()

    return app


def main() -> None:
    import uvicorn
    uvicorn.run(create_app(), host=os.environ.get("FRP_HOST", "127.0.0.1"), port=int(os.environ.get("FRP_PORT", 8000)))


if __name__ == "__main__":
    main()
