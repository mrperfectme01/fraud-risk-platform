"""Write the fraud-model evaluation: reports/model_eval.md, reports/model_eval.json, plots in
reports/figures/, and dataset-level findings in reports/paysim_findings.json.

Every number in these files is computed from the training result or the data; nothing is typed in.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from . import config  # noqa: E402
from .features import drained_mask  # noqa: E402

# Validated categorical palette (fixed order), text and grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [BLUE, ORANGE, AQUA]


def pct(x, dp=2) -> str:
    return "n/a" if x is None else f"{100 * x:.{dp}f}%"


def f4(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def paysim_findings(df: pd.DataFrame) -> dict:
    """Dataset-level facts the README quotes (whole dataset, all steps)."""
    fraud = df["isFraud"].to_numpy() == 1
    tc = df["type"].astype(str).isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    drained = drained_mask(df)
    nd = fraud & ~drained
    err = np.abs(df["oldbalanceOrg"].to_numpy(float) - df["amount"].to_numpy(float)
                 - df["newbalanceOrig"].to_numpy(float)) > 0.01
    return {
        "rows": int(len(df)), "frauds": int(fraud.sum()),
        "fraud_drain_share": float(drained[fraud].mean()),
        "legit_transfer_cashout_drains": int((drained & tc & ~fraud).sum()),
        "non_drain_frauds": int(nd.sum()),
        "non_drain_frauds_at_10m_cap": int((nd & (df["amount"].to_numpy(float) == 1e7)).sum()),
        "non_drain_frauds_zero_balance": int((nd & (df["oldbalanceOrg"].to_numpy(float) == 0)).sum()),
        "post_payment_mismatch_share_fraud": float(err[fraud & tc].mean()),
        "post_payment_mismatch_share_legit_transfer_cashout": float(err[~fraud & tc].mean()),
    }


def _figures(result: dict, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    m = result["meta"]["metrics"]
    y, hard = result["y_te"], result["hard_te"]
    files = []

    # 1. precision-recall curves: all test fraud vs hard subset
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sub = (y == 0) | hard
    for ax, mask, title in ((axes[0], np.ones_like(y, bool), "All test-period fraud"),
                            (axes[1], sub, "Hard cases only (no full-balance drain)")):
        for (name, s), c in zip(result["curves"].items(), SERIES):
            p, r, _ = precision_recall_curve(y[mask], s[mask])
            ax.plot(r, p, color=c, linewidth=2, label=name)
        _style(ax, title, "Recall", "Precision")
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    files.append("pr_curves_test.png")
    fig.savefig(fig_dir / files[-1], dpi=130)
    plt.close(fig)

    # 2. confusion matrices of the production model at both thresholds
    prod = m["models"]["LightGBM (production)"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, title in ((axes[0], "at_step_up_budget", "Step-up threshold"),
                           (axes[1], "at_block_budget", "Block threshold")):
        r = prod[key]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(np.maximum(cm, 1), cmap="Blues", norm=LogNorm(vmin=1, vmax=max(cm.max(), 10)))
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=11,
                    color="white" if v > cm.max() ** 0.5 else INK)
        ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
        ax.set_yticks([0, 1], ["Legit", "Fraud"])
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.tick_params(colors=INK2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    files.append("confusion_matrices_lightgbm.png")
    fig.savefig(fig_dir / files[-1], dpi=130)
    plt.close(fig)

    # 3. score distribution with thresholds
    s = np.clip(result["scores_te"], 1e-7, 1)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bins = np.linspace(-7, 0, 71)
    ax.hist(np.log10(s[y == 0]), bins=bins, density=True, color=BLUE, alpha=0.75, label="Legit", edgecolor="white")
    ax.hist(np.log10(s[y == 1]), bins=bins, density=True, color=ORANGE, alpha=0.75, label="Fraud", edgecolor="white")
    for key, ls in (("step_up", "--"), ("block", ":")):
        t = prod["thresholds"][key]
        ax.axvline(np.log10(max(t, 1e-7)), color=INK2, linestyle=ls, linewidth=1.5,
                   label=f"{key.replace('_', '-')} threshold")
    _style(ax, "LightGBM risk score on the test period", "log10(risk score)", "Density")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    files.append("score_distribution.png")
    fig.savefig(fig_dir / files[-1], dpi=130)
    plt.close(fig)

    # 4. ablation: recall at the block budget, overall vs hard cases
    rows = [("Full feature set", prod)] + list(m["ablations"].items())
    labels = [r[0] for r in rows]
    overall = [r[1]["at_block_budget"]["recall"] for r in rows]
    hardr = [r[1]["hard_subset"]["at_block_budget"]["recall"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    yy = np.arange(len(rows))
    ax.barh(yy - 0.18, overall, height=0.34, color=BLUE, label="All fraud")
    ax.barh(yy + 0.18, hardr, height=0.34, color=ORANGE, label="Hard cases")
    for i, (a, b) in enumerate(zip(overall, hardr)):
        ax.text(a + 0.01, i - 0.18, pct(a, 1), va="center", fontsize=9, color=INK)
        ax.text(b + 0.01, i + 0.18, pct(b, 1), va="center", fontsize=9, color=INK)
    ax.set_yticks(yy, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    _style(ax, f"Fraud recall at the {pct(config.FPR_BUDGET_BLOCK, 1)} block budget (test period)", "Recall")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    files.append("ablation_recall.png")
    fig.savefig(fig_dir / files[-1], dpi=130)
    plt.close(fig)

    # 5. feature importance (gain share)
    imp = result["importance"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(imp["feature"], imp["gain_share"], color=BLUE)
    ax.invert_yaxis()
    _style(ax, "LightGBM feature importance (share of total gain)", "Share of gain")
    fig.tight_layout()
    files.append("feature_importance.png")
    fig.savefig(fig_dir / files[-1], dpi=130)
    plt.close(fig)
    return files


def _rates_row(name: str, r: dict) -> str:
    s, b = r["at_step_up_budget"], r["at_block_budget"]
    return (f"| {name} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {pct(s['precision'])} | {pct(s['recall'])} | "
            f"{pct(s['fpr'], 3)} | {pct(b['precision'])} | {pct(b['recall'])} | {pct(b['fpr'], 3)} |")


def _render_md(result: dict, source: str, figs: list[str]) -> str:
    meta, m = result["meta"], result["meta"]["metrics"]
    su, bl = pct(config.FPR_BUDGET_STEP_UP), pct(config.FPR_BUDGET_BLOCK)
    sp = m["split"]
    prod = m["models"]["LightGBM (production)"]
    L = [f"# Fraud model evaluation (out-of-time)", "",
         f"* **Data:** {source}",
         f"* **Production model:** LightGBM, version `{meta['model_version']}`, trained {meta['trained_at_utc']}, "
         f"{meta['best_iteration']} trees, {len(meta['features'])} features known at authorisation time",
         f"* **FP budgets (from `frp/config.py`):** step-up {su} of legit traffic, block {bl}. Thresholds are "
         "chosen on the validation period and applied unchanged to the test period.",
         "* **Reproduce:** `python -m frp.pipeline --steps train_fraud` (writes this file, `model_eval.json` and `figures/`)",
         f"* Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}", "",
         "## Data split (by `step`, no shuffling)", "",
         "| Split | Steps | Rows | Frauds | Fraud rate |", "|---|---|---|---|---|"]
    for k, v in sp.items():
        L.append(f"| {k} | {v['first_step']}–{v['last_step']} | {v['rows']:,} | {v['frauds']:,} | {pct(v['fraud_rate'], 3)} |")
    L += ["", "The fraud rate is not constant over time: in PaySim, legitimate volume falls sharply in the later steps "
          "while fraud continues at a similar hourly rate. Precision on the test period is therefore not directly "
          "comparable with the validation period.", "",
          "## Class imbalance", "",
          "Decisions use thresholds set at a fixed false-positive rate, so the model's scores don't need to be "
          "calibrated probabilities. Class weighting therefore only changes how strongly the trees focus on the rare "
          "fraud class while fitting. Three `scale_pos_weight` values were tried and the one with the best validation "
          "recall at the block budget was kept (ties: higher PR-AUC on the validation hard cases, then overall "
          "validation PR-AUC, then the smaller weight). Trees stop early on validation log-loss, weighted like the "
          "training objective: ranking metrics such as PR-AUC saturate on PaySim's validation period after the "
          "first tree, so they can't be used to decide when to stop.", "",
          "| Candidate | scale_pos_weight | Trees (early stopping) | Val PR-AUC | Val hard-case PR-AUC | Val recall @ block budget |",
          "|---|---|---|---|---|---|"]
    for r in m["imbalance"]:
        mark = " **(chosen)**" if r["candidate"] == m["chosen_imbalance"]["candidate"] else ""
        L.append(f"| `{r['candidate']}`{mark} | {r['scale_pos_weight']:.1f} | {r['best_iteration']} | "
                 f"{r['val_pr_auc']:.4f} | {r['val_hard_pr_auc']:.4f} (n={r['val_hard_frauds']}) | {pct(r['val_recall_at_block'])} |")
    hdr = (f"| Model | ROC-AUC | PR-AUC | Precision @ step-up | Recall @ step-up | FPR @ step-up | "
           f"Precision @ block | Recall @ block | FPR @ block |")
    L += ["", f"## Main results (test period, {sp['test']['frauds']:,} frauds)", "",
          f"Step-up budget {su}, block budget {bl}; each model gets its own thresholds from validation.", "",
          hdr, "|---|---|---|---|---|---|---|---|---|"]
    L += [_rates_row(n, r) for n, r in m["models"].items()]
    L += ["", "The post-payment benchmark uses balances that only exist after the payment posts, so it can't be "
          "deployed; it's shown to make the leakage visible.", "",
          "## Confusion matrices: production model, test period", ""]
    for key, title in (("at_step_up_budget", "Step-up threshold"), ("at_block_budget", "Block threshold")):
        r = prod[key]
        L += [f"**{title}** ({prod['thresholds'][key.split('_budget')[0].replace('at_', '')]:.6g})", "",
              "| | Not flagged | Flagged |", "|---|---|---|",
              f"| Legit | {r['tn']:,} | {r['fp']:,} |", f"| Fraud | {r['fn']:,} | {r['tp']:,} |", ""]
    hc = m["hard_cases"]
    L += ["## Hard cases: fraud that does not drain the full balance", "",
          f"{pct(1 - hc['share_of_test_fraud'])} of test-period fraud moves the account's exact available balance, which "
          f"{pct(hc['legit_drain_rate'], 3)} of legitimate test transactions do. Overall scores are near-perfect for "
          f"that reason, so the remaining **{hc['test_frauds']:,} hard frauds** are evaluated separately, against all "
          "legitimate test transactions, at the same thresholds. Most of them are still separable by another "
          "simulator pattern (the per-transfer amount cap, or a zero-balance account): see "
          "[hard_case_breakdown.md](hard_case_breakdown.md).", "",
          "| Model | Hard frauds | PR-AUC (hard) | Recall @ step-up | Recall @ block | Precision @ block |",
          "|---|---|---|---|---|---|"]
    for n, r in m["models"].items():
        h = r["hard_subset"]
        L.append(f"| {n} | {h['frauds']:,} | {f4(h['pr_auc'])} | {pct(h['at_step_up_budget']['recall'])} | "
                 f"{pct(h['at_block_budget']['recall'])} | {pct(h['at_block_budget']['precision'])} |")
    L += ["", "## Ablation: without the full-balance-drain giveaway", "",
          "* **No drain features:** removes `orig_drained` and `amount_to_balance`, the features that encode "
          "amount == balance directly. Rule C02 (full-balance drain) is also switched off in the decision engine.",
          "* **No drain features, no origin balance:** also removes `oldbalanceOrg` and `orig_zero_balance_pre`, so "
          "the model can't reconstruct the drain from the raw amount and balance.", "",
          "| Feature set | PR-AUC | Recall @ step-up | Recall @ block | Precision @ block | Hard recall @ block | Hard PR-AUC |",
          "|---|---|---|---|---|---|---|"]
    for n, r in [("Full (production)", prod)] + list(m["ablations"].items()):
        h = r["hard_subset"]
        L.append(f"| {n} | {r['pr_auc']:.4f} | {pct(r['at_step_up_budget']['recall'])} | "
                 f"{pct(r['at_block_budget']['recall'])} | {pct(r['at_block_budget']['precision'])} | "
                 f"{pct(h['at_block_budget']['recall'])} | {f4(h['pr_auc'])} |")
    e, ea = m["decision_engine"], m["ablations"]["No drain features"]["decision_engine_without_C02"]
    L += ["", "## Decision engine (model + RBI-mapped rules), test period", "",
          "| Engine | Fraud intercepted (step-up or block) | Fraud blocked | Hard fraud intercepted | False-decline rate | Step-up friction on legit | Fraud value allowed |",
          "|---|---|---|---|---|---|---|"]
    for n, x in (("Production (all controls)", e), ("Ablation: no drain features, C02 off", ea)):
        L.append(f"| {n} | {pct(x['fraud_recall_any_intervention'])} | {pct(x['fraud_recall_blocked'])} | "
                 f"{pct(x['hard_recall_any_intervention'])} | {pct(x['false_decline_rate'], 3)} | "
                 f"{pct(x['step_up_friction_rate'], 3)} | {x['fraud_amount_allowed']:,.0f} of {x['fraud_amount_total']:,.0f} |")
    lat = m["scoring_latency_ms"]
    L += ["", "Per-control results: `control_effectiveness.csv`. Feature importance: `fraud_feature_importance.csv`.", "",
          "## Scoring latency (production model)", "",
          f"Single-row `predict_proba`, as the API calls it, over {lat['n']} test rows on the training machine: "
          f"p50 {lat['p50']:.2f} ms, p95 {lat['p95']:.2f} ms. Model inference only; API overhead is measured in the "
          "load test.", "", "## Figures", ""]
    L += [f"![{f}](figures/{f})" for f in figs]
    L += ["", "## Limitations", "",
          "* PaySim is simulated, and its fraud follows a few mechanical patterns; real-world fraud models score far lower.",
          "* Early stopping and threshold selection both use the validation period; the test period is untouched.",
          "* Velocity rules rarely fire on PaySim because customer IDs seldom repeat.", ""]
    return "\n".join(L)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def write_reports(result: dict, source: str, df: pd.DataFrame | None = None, out_dir: Path | None = None,
                  scored_path: Path | None = None) -> None:
    out = Path(out_dir or config.REPORTS)
    out.mkdir(parents=True, exist_ok=True)
    result["scored_test"].to_parquet(scored_path or config.FRAUD_TEST_SCORED, index=False)
    result["controls"].to_csv(out / "control_effectiveness.csv", index=False)
    result["importance"].to_csv(out / "fraud_feature_importance.csv", index=False)
    figs = _figures(result, out / "figures")
    meta = result["meta"]
    (out / "model_eval.json").write_text(json.dumps(_jsonable(
        {"source": source, "model_version": meta["model_version"], "trained_at_utc": meta["trained_at_utc"],
         "fpr_budgets": meta["fpr_budgets"], "thresholds": meta["thresholds"], "metrics": meta["metrics"]}),
        indent=2), encoding="utf-8")
    (out / "model_eval.md").write_text(_render_md(result, source, figs), encoding="utf-8")
    if df is not None:
        (out / "paysim_findings.json").write_text(json.dumps(paysim_findings(df), indent=2), encoding="utf-8")
    print(f"[fraud] model_eval.md, model_eval.json and {len(figs)} figures written to {out}")
