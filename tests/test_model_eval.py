"""Phase 1: LightGBM training, hard-case/ablation evaluation, report and README generation."""
import json

import numpy as np
import pandas as pd

from frp import config
from frp.controls import decide
from frp.features import (DRAIN_FEATURES, FEATURES, FEATURES_NO_DRAIN, FEATURES_NO_ORIGIN_BALANCE,
                          ORIGIN_BALANCE_FEATURES, drained_mask, hard_fraud_mask)


def test_ablation_feature_sets_remove_the_drain_giveaway():
    assert not set(DRAIN_FEATURES) & set(FEATURES_NO_DRAIN)
    assert not (set(DRAIN_FEATURES) | set(ORIGIN_BALANCE_FEATURES)) & set(FEATURES_NO_ORIGIN_BALANCE)
    assert set(FEATURES_NO_ORIGIN_BALANCE) < set(FEATURES_NO_DRAIN) < set(FEATURES)


def test_drain_and_hard_masks():
    df = pd.DataFrame({"amount": [100.0, 50.0, 100.0, 10.0], "oldbalanceOrg": [100.0, 100.0, 0.0, 100.0],
                       "isFraud": [1, 1, 1, 0]})
    assert drained_mask(df).tolist() == [True, False, False, False]
    assert hard_fraud_mask(df).tolist() == [False, True, True, False]


def test_disabled_control_never_fires():
    df = pd.DataFrame([{"type": "TRANSFER", "amount": 1000.0, "oldbalanceOrg": 1000.0, "nameDest": "Cx",
                        "hour_txn_count": 1, "day_cum_amount": 1000.0}])
    on, r_on, _ = decide(df, np.array([0.0]), 0.5, 0.9, set())
    off, r_off, hits = decide(df, np.array([0.0]), 0.5, 0.9, set(), disabled=frozenset({"C02"}))
    assert on[0] == "step_up" and "C02" in r_on[0]
    assert off[0] == "allow" and r_off[0] == "" and not hits["C02"].any()


def test_lightgbm_training_result(trained_model_dir):
    _, res = trained_model_dir
    meta, m = res["meta"], res["meta"]["metrics"]
    assert meta["algorithm"] == "LGBMClassifier"
    assert set(m["models"]) >= {"LightGBM (production)", "HistGradientBoosting", "Logistic regression"}
    assert set(m["ablations"]) == {"No drain features", "No drain features, no origin balance"}
    assert [r["candidate"] for r in m["imbalance"]] == list(config.IMBALANCE_CANDIDATES)
    assert meta["scale_pos_weight"] == m["chosen_imbalance"]["scale_pos_weight"]
    assert meta["best_iteration"] > 5        # early stopping must not collapse to a one-tree model
    assert meta["thresholds"]["block"] >= meta["thresholds"]["step_up"]
    prod = m["models"]["LightGBM (production)"]
    for key in ("at_step_up_budget", "at_block_budget"):        # confusion matrix covers the whole test set
        r = prod[key]
        assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == meta["split"]["test_rows"]
    assert prod["hard_subset"]["frauds"] == m["hard_cases"]["test_frauds"]
    assert m["scoring_latency_ms"]["p95"] > 0
    assert "decision_engine_without_C02" in m["ablations"]["No drain features"]


def test_write_reports_and_readme(trained_model_dir, synthetic_df, tmp_path):
    from frp.model_eval import write_reports
    from frp.readme_results import END, START, render, update_readme
    _, res = trained_model_dir
    write_reports(res, "synthetic test data", synthetic_df, out_dir=tmp_path, scored_path=tmp_path / "s.parquet")

    md = (tmp_path / "model_eval.md").read_text(encoding="utf-8")
    for section in ("## Main results", "## Confusion matrices", "## Hard cases", "## Ablation", "## Class imbalance"):
        assert section in md
    for f in ("pr_curves_test.png", "confusion_matrices_lightgbm.png", "score_distribution.png",
              "ablation_recall.png", "feature_importance.png"):
        assert (tmp_path / "figures" / f).stat().st_size > 1000
    ev = json.loads((tmp_path / "model_eval.json").read_text())
    findings = json.loads((tmp_path / "paysim_findings.json").read_text())
    assert findings["frauds"] == int(synthetic_df["isFraud"].sum())

    # README numbers come from the JSON; a replay from another model version is left out
    (tmp_path / "api_replay.json").write_text(json.dumps({"model_version": "stale", "n": 1}))
    text = render(tmp_path)
    assert f"{ev['metrics']['models']['LightGBM (production)']['pr_auc']:.4f}" in text
    assert "API replay" not in text
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold numbers\n{END}\noutro\n", encoding="utf-8")
    update_readme(readme, tmp_path)
    out = readme.read_text(encoding="utf-8")
    assert "old numbers" not in out and out.startswith("intro") and out.rstrip().endswith("outro")


def test_hard_case_breakdown_groups_partition_the_hard_frauds(tmp_path):
    from frp.hard_cases import AMOUNT_CAP, breakdown, write
    te = pd.DataFrame({"isFraud": [1, 1, 1, 1, 0, 0],
                       "amount": [500.0, AMOUNT_CAP, 70.0, 40.0, AMOUNT_CAP, 5.0],
                       "oldbalanceOrg": [500.0, 2e7, 0.0, 900.0, 3e7, 100.0]})
    res = breakdown(te, np.array([0.9, 0.9, 0.1, 0.6, 0.2, 0.0]), {"step_up": 0.3, "block": 0.8})
    g = res["groups"]
    assert res["hard_frauds"] == 3 and res["legit_at_cap"] == 1          # row 0 drains: not hard
    assert sum(v["frauds"] for v in g.values()) == 3
    assert g["exactly at the 10,000,000 cap"] == {"frauds": 1, "caught_at_step_up": 1, "caught_at_block": 1}
    assert g["neither pattern"] == {"frauds": 1, "caught_at_step_up": 1, "caught_at_block": 0}
    write(res | {"model_version": "x"}, tmp_path)
    assert "neither pattern" in (tmp_path / "hard_case_breakdown.md").read_text(encoding="utf-8")
