"""Locust load test for POST /v1/score.

Run through `python -m frp.loadtest` (starts the API, runs several load levels, writes reports/load_test.md),
or on its own against a running API:

  set FRP_LOADTEST_PAYLOADS=data/loadtest/payloads.json
  locust -f loadtest/locustfile.py --headless -u 10 -r 10 --run-time 60s --host http://127.0.0.1:8000

Each simulated user sends test-period PaySim transactions back to back (no think time unless
FRP_LOADTEST_WAIT_S is set), so the user count is the number of requests in flight.
"""
import itertools
import json
import os
import random
import uuid

from locust import HttpUser, constant, task

_PAYLOADS = json.loads(open(os.environ.get("FRP_LOADTEST_PAYLOADS", "data/loadtest/payloads.json"),
                            encoding="utf-8").read())
_COUNTER = itertools.count()


class ScoringUser(HttpUser):
    wait_time = constant(float(os.environ.get("FRP_LOADTEST_WAIT_S", 0)))

    def on_start(self):
        self._rng = random.Random()

    @task
    def score(self):
        body = dict(self._rng.choice(_PAYLOADS))
        body["transaction_id"] = f"LT-{next(_COUNTER)}-{uuid.uuid4().hex[:8]}"
        with self.client.post("/v1/score", json=body, name="POST /v1/score", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
            elif r.json().get("decision") not in ("allow", "step_up", "block"):
                r.failure("response without a decision")
            else:
                r.success()
