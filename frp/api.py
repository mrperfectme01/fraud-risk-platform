"""Flask REST API for real-time allow / step-up / block decisions.

  python -m frp.api                       # serves on http://127.0.0.1:5000

  POST /v1/score           score one transaction (PaySim schema) -> decision + reasons + audit receipt
  GET  /v1/controls        control catalogue with RBI Master Direction mapping
  GET  /v1/audit/verify    re-verify the whole hash chain
  POST /v1/audit/anchor    publish the current head hash outside the database
  GET  /health             liveness + model version and thresholds
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, request

from .controls import catalogue
from .scoring import FraudScorer, validate


def create_app(model_dir=None, audit_db=None) -> Flask:
    app = Flask(__name__)
    scorer = FraudScorer(model_dir, audit_db)
    app.config["scorer"] = scorer

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_version": scorer.meta["model_version"],
                        "thresholds": scorer.meta["thresholds"], "fpr_budgets": scorer.meta["fpr_budgets"]})

    @app.post("/v1/score")
    def score():
        txn = request.get_json(silent=True)
        errors = validate(txn)
        if errors:
            return jsonify({"error": "invalid transaction", "details": errors}), 400
        return jsonify(scorer.score(txn))

    @app.get("/v1/controls")
    def controls():
        return jsonify(catalogue())

    @app.get("/v1/audit/verify")
    def audit_verify():
        res = scorer.audit.verify()
        return jsonify(res), (200 if res["valid"] else 409)

    @app.post("/v1/audit/anchor")
    def audit_anchor():
        return jsonify(scorer.audit.anchor())

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("FRP_HOST", "127.0.0.1"), port=int(os.environ.get("FRP_PORT", 5000)))
