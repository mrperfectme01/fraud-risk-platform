"""SHAP reason codes for step-up / block decisions, plus the global SHAP report.

  python -m frp.explain     # production model from MLflow -> reports/explainability.md, shap_global.csv,
                            # shap_latency.json, figures/shap_summary.png, figures/shap_importance.png

Contributions are SHAP values from TreeExplainer in the model's log-odds space: base value + sum of
contributions = logit(risk score). Reason codes are the top features pushing the score UP (towards fraud).
"""
from __future__ import annotations

import json
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, machine
from .features import TX_TYPES, build_features

TOP_K = 3

# shap announces on every call that LightGBM binary output is now one array per class; shap_values() handles both.
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer", category=UserWarning)

# Human-readable text per feature. Binary features have (text when 0, text when 1).
FEATURE_TEXT: dict[str, str | tuple[str, str]] = {
    "amount": "Payment amount",
    "log_amount": "Payment amount (log scale)",
    "oldbalanceOrg": "Sender's balance before the payment",
    "oldbalanceDest": "Recipient's balance before the payment",
    "amount_to_balance": "Amount compared with the sender's balance",
    "orig_drained": ("Payment leaves money in the sender's account", "Payment empties the sender's entire balance"),
    "orig_zero_balance_pre": ("Sender's account had funds", "Sender's account was empty before the payment"),
    "dest_zero_balance_pre": ("Recipient's account had funds", "Recipient's account was empty before the payment"),
    "dest_is_merchant": ("Recipient is an individual, not a merchant", "Recipient is a merchant"),
    "hour_of_day": "Time of day",
    **{f"type_{t}": (f"Payment type is not {t}", f"Payment type is {t}") for t in TX_TYPES},
}
SHORT_NAME = {f: (t if isinstance(t, str) else t[1].replace("Payment type is ", "Type: ")) for f, t in FEATURE_TEXT.items()}
SHORT_NAME |= {"orig_drained": "Empties sender's balance", "orig_zero_balance_pre": "Sender balance was zero",
               "dest_zero_balance_pre": "Recipient balance was zero", "dest_is_merchant": "Recipient is a merchant"}


def describe(feature: str, value: float) -> str:
    text = FEATURE_TEXT[feature]
    if isinstance(text, tuple):
        return text[int(value >= 0.5)]
    if feature == "hour_of_day":
        return f"{text}: hour {int(value)}"
    if feature == "amount_to_balance":
        return f"{text}: {value:,.2f}x"
    if feature == "log_amount":
        return f"{text}: {value:.2f}"
    return f"{text}: {value:,.2f}"


class ReasonExplainer:
    """Wraps shap.TreeExplainer around the production LightGBM model."""

    def __init__(self, model, features: list[str]):
        import shap
        missing = [f for f in features if f not in FEATURE_TEXT]
        if missing:
            raise ValueError(f"no human-readable text for features {missing}")
        self.features = list(features)
        self.explainer = shap.TreeExplainer(model)
        ev = np.ravel(self.explainer.expected_value)
        self.base_value = float(ev[-1])

    def shap_values(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = X[self.features].to_numpy(float) if isinstance(X, pd.DataFrame) else np.asarray(X, float)
        sv = self.explainer.shap_values(arr)    # plain array: avoids per-call DataFrame overhead
        if isinstance(sv, list):           # older shap: one array per class
            sv = sv[-1]
        sv = np.asarray(sv)
        return sv[..., -1] if sv.ndim == 3 else sv

    def top_reasons(self, X_row: pd.DataFrame, k: int = TOP_K) -> list[dict]:
        """Top-k features pushing this row's score up; fewer if fewer than k push it up."""
        arr = X_row[self.features].to_numpy(float)
        contrib, values = self.shap_values(arr)[0], arr[0]
        order = [i for i in np.argsort(-contrib) if contrib[i] > 0][:k]
        return [{"code": self.features[i], "description": describe(self.features[i], values[i]),
                 "value": round(float(values[i]), 4), "contribution": round(float(contrib[i]), 4)}
                for i in order]


# ---------------------------------------------------------------- reports

def _pct(a, q) -> float:
    return round(float(np.percentile(a, q)), 3)


def _timed(fn, items, warmup: int = 20) -> list[float]:
    for it in items[:warmup]:
        fn(it)
    out = []
    for it in items:
        t0 = time.perf_counter()
        fn(it)
        out.append((time.perf_counter() - t0) * 1000)
    return out


def measure_latency(bundle, te: pd.DataFrame, n: int = 300) -> dict:
    """Added latency of reason codes, on test transactions the model flags (score > step-up threshold).
    The added latency is measured directly: the time spent in the SHAP step while FraudScorer.score runs.
    Cross-check: each transaction is scored with and without reason codes (random order per pair, separate
    scorers and temporary audit trails) and the per-transaction differences are summarised."""
    from .scoring import REQUIRED_NUMERIC, FraudScorer
    X = build_features(te, bundle.features)
    flagged = te[bundle.model.predict_proba(X)[:, 1] > bundle.thresholds["step_up"]]
    sample = flagged.sample(min(n, len(flagged)), random_state=config.RANDOM_STATE)
    rows = [build_features(sample.iloc[[i]], bundle.features) for i in range(len(sample))]
    expl = ReasonExplainer(bundle.model, bundle.features)
    shap_ms = _timed(lambda r: expl.top_reasons(r), rows)
    predict_ms = _timed(lambda r: bundle.model.predict_proba(r), rows)

    txns = [{k: (int(r[k]) if k == "step" else r[k]) for k in ["step", "type", "nameOrig", "nameDest", *REQUIRED_NUMERIC]}
            | {"transaction_id": f"lat-{i}"} for i, r in enumerate(sample.to_dict("records"))]
    rng = np.random.default_rng(config.RANDOM_STATE)
    with tempfile.TemporaryDirectory() as d:
        on = FraudScorer(bundle, audit_db=Path(d) / "on.db", explain=True)
        off = FraudScorer(bundle, audit_db=Path(d) / "off.db", explain=False)
        for t in txns[:20]:
            on.score(t), off.score(t)
        in_scoring: list[float] = []
        inner = on.explainer.top_reasons

        def timed_top_reasons(X_row, k=TOP_K):
            t0 = time.perf_counter()
            out = inner(X_row, k)
            in_scoring.append((time.perf_counter() - t0) * 1000)
            return out
        on.explainer.top_reasons = timed_top_reasons
        t_on, t_off, n_codes = [], [], []
        for t in txns:
            if rng.random() < 0.5:
                r_on, r_off = on.score(t), off.score(t)
            else:
                r_off, r_on = off.score(t), on.score(t)
            t_on.append(r_on["latency_ms"]), t_off.append(r_off["latency_ms"])
            if r_on["decision"] in ("step_up", "block"):
                n_codes.append(len(r_on["reason_codes"]))
    stats = lambda a: {"p50": _pct(a, 50), "p95": _pct(a, 95), "p99": _pct(a, 99)}  # noqa: E731
    diff = np.array(t_on) - np.array(t_off)
    return {"transactions": len(sample), "selection": "test-period transactions with model score above the step-up threshold",
            "shap_call_ms": stats(shap_ms), "model_predict_ms": stats(predict_ms),
            "added_ms": stats(in_scoring),
            "score_with_reasons_ms": stats(t_on), "score_without_reasons_ms": stats(t_off),
            "paired_difference_ms": {"p25": _pct(diff, 25), "median": _pct(diff, 50), "p75": _pct(diff, 75)},
            "machine": machine.describe(),
            "flagged_decisions_with_codes": int(sum(c > 0 for c in n_codes)), "flagged_decisions": len(n_codes)}


def _plots(sv: np.ndarray, X: pd.DataFrame, features: list[str], title: str, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from matplotlib.colors import LinearSegmentedColormap
    names = [SHORT_NAME[f] for f in features]
    cmap = LinearSegmentedColormap.from_list("lowhigh", ["#257de0", "#d9d9d9", "#f47230"])
    plt.figure()
    shap.summary_plot(sv, X[features].to_numpy(float), feature_names=names, cmap=cmap, show=False,
                      max_display=len(features), plot_size=(9, 6.5))
    fig = plt.gcf()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color="#191919")
    plt.xlabel("SHAP value (impact on log-odds of fraud)", color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(fig_dir / "shap_summary.png", dpi=150)
    plt.close("all")

    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([names[i] for i in order], mean_abs[order], color="#257de0", height=0.6)
    ax.set_xlabel("Mean |SHAP value| (log-odds)", color="#191919")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color="#191919")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fig_dir / "shap_importance.png", dpi=150)
    plt.close(fig)


def run(bundle=None, df: pd.DataFrame | None = None, out_dir: Path = config.REPORTS,
        legit_sample: int = 20_000, n_latency: int = 300) -> dict:
    from .hard_cases import AMOUNT_CAP
    from .features import drained_mask
    from .train_fraud import time_split
    if bundle is None:
        from . import registry
        bundle = registry.load_bundle()
    if df is None:
        df = pd.read_parquet(config.PAYSIM_MASKED)
    out_dir, fig_dir = Path(out_dir), Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    te = time_split(df)[2]
    feats = bundle.features
    expl = ReasonExplainer(bundle.model, feats)

    # global SHAP on all test frauds + a random sample of legit test transactions
    fraud = te[te["isFraud"] == 1]
    legit = te[te["isFraud"] == 0]
    legit = legit.sample(min(legit_sample, len(legit)), random_state=config.RANDOM_STATE)
    sub = pd.concat([fraud, legit])
    Xs = build_features(sub, feats)
    sv = expl.shap_values(Xs)
    y = sub["isFraud"].to_numpy()
    score = bundle.model.predict_proba(Xs)[:, 1]
    raw = bundle.model.predict(Xs, raw_score=True)      # log-odds; probabilities saturate at 1.0
    additivity_err = float(np.max(np.abs(expl.base_value + sv.sum(axis=1) - raw)))
    title = (f"SHAP values on the out-of-time test period\n"
             f"Sample: all {len(fraud):,} frauds + {len(legit):,} random legitimate transactions")
    _plots(sv, Xs, feats, title, fig_dir)
    glob = pd.DataFrame({"feature": feats, "description": [SHORT_NAME[f] for f in feats],
                         "mean_abs_shap": np.abs(sv).mean(axis=0),
                         "mean_abs_shap_fraud": np.abs(sv[y == 1]).mean(axis=0),
                         "mean_abs_shap_legit": np.abs(sv[y == 0]).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    glob.to_csv(out_dir / "shap_global.csv", index=False, float_format="%.6f")

    # how often each feature is a top-3 reason on flagged transactions
    flagged = score > bundle.thresholds["step_up"]
    top_counts: dict[str, int] = {}
    for row in sv[flagged]:
        for i in [i for i in np.argsort(-row) if row[i] > 0][:TOP_K]:
            top_counts[feats[i]] = top_counts.get(feats[i], 0) + 1

    # examples: one real test transaction per pattern, as the API would explain it
    is_drain, is_cap, zero = drained_mask(te), te["amount"].to_numpy() == AMOUNT_CAP, te["oldbalanceOrg"].to_numpy() == 0
    y_te = te["isFraud"].to_numpy()
    s_te = bundle.model.predict_proba(build_features(te, feats))[:, 1]
    picks = {"fraud, drains the full balance": (y_te == 1) & is_drain,
             "fraud, exactly at the 10,000,000 cap": (y_te == 1) & ~is_drain & is_cap,
             "fraud, from a zero-balance account": (y_te == 1) & ~is_drain & ~is_cap & zero,
             "legit, flagged for step-up": (y_te == 0) & (s_te > bundle.thresholds["step_up"])}
    examples = []
    for label, mask in picks.items():
        idx = np.flatnonzero(mask)
        if len(idx):
            i = idx[0]
            r = te.iloc[[i]]
            examples.append({"case": label, "type": str(r["type"].iloc[0]), "amount": float(r["amount"].iloc[0]),
                             "risk_score": float(s_te[i]), "reason_codes": expl.top_reasons(build_features(r, feats))})

    latency = measure_latency(bundle, te, n=n_latency)
    result = {"model_version": bundle.model_sha, "registry_version": bundle.model_version,
              "sample": {"frauds": len(fraud), "legit": len(legit)}, "base_value_logodds": expl.base_value,
              "max_additivity_error": additivity_err, "top3_reason_frequency_on_flagged": top_counts,
              "flagged_in_sample": int(flagged.sum()), "examples": examples, "latency": latency}
    (out_dir / "shap_latency.json").write_text(json.dumps(latency | {"model_version": bundle.model_sha,
                                                                     "registry_version": bundle.model_version}, indent=2))
    (out_dir / "explainability.json").write_text(json.dumps(result, indent=2, default=float))
    _write_md(result, glob, out_dir)
    print(f"[explain] reports written to {out_dir} | SHAP call p95 {latency['shap_call_ms']['p95']} ms | "
          f"SHAP step inside scoring p95 {latency['added_ms']['p95']} ms")
    return result


def _write_md(r: dict, glob: pd.DataFrame, out_dir: Path) -> None:
    lat = r["latency"]
    pd_ = lat["paired_difference_ms"]
    L = ["# Explainability: SHAP reason codes", "",
         "_Generated by `python -m frp.explain` from the production model; don't edit by hand._", "",
         f"Model `{r['model_version']}` ({r['registry_version']}). Every step-up or block decision returns up to "
         f"{TOP_K} reason codes: the features with the largest positive SHAP contribution (TreeExplainer, log-odds), "
         "i.e. the ones pushing that transaction's score towards fraud. They are returned in the API response and "
         "written to the audit trail (code and contribution only; the feature values stay out of the log). Allowed "
         "transactions get no reason codes, and a decision made only by a rule may have fewer than three, or none, "
         "when the model score itself is low.", "",
         f"Check: base value + sum of SHAP values reproduces the model's log-odds to within "
         f"{r['max_additivity_error']:.1e} on the sample below.", "",
         "## Global importance", "",
         f"Sample: all {r['sample']['frauds']:,} test-period frauds and {r['sample']['legit']:,} random legitimate "
         "test-period transactions. Frauds are over-represented on purpose so their pattern is visible.", "",
         "![SHAP summary](figures/shap_summary.png)", "", "![Mean |SHAP|](figures/shap_importance.png)", "",
         "| Feature | Mean \\|SHAP\\| (all) | On fraud | On legit | Top-3 reason on flagged |", "|---|---|---|---|---|"]
    n_flag = max(r["flagged_in_sample"], 1)
    for _, g in glob.iterrows():
        c = r["top3_reason_frequency_on_flagged"].get(g["feature"], 0)
        L.append(f"| {g['description']} | {g['mean_abs_shap']:.3f} | {g['mean_abs_shap_fraud']:.3f} | "
                 f"{g['mean_abs_shap_legit']:.3f} | {c / n_flag:.0%} |")
    L += ["", f"'Top-3 reason on flagged' is the share of the {r['flagged_in_sample']:,} sampled transactions above the "
          "step-up threshold where that feature is one of the three reason codes.", "",
          "## Example reason codes (real test-period transactions)", ""]
    for ex in r["examples"]:
        L.append(f"**{ex['case']}**: {ex['type']} of {ex['amount']:,.2f}, risk score {ex['risk_score']:.3g}")
        L += [f"{i}. `{c['code']}`: {c['description']} (contribution +{c['contribution']:.3f})"
              for i, c in enumerate(ex["reason_codes"], 1)] or ["(no feature pushes the score up)"]
        L.append("")
    L += ["## Latency", "",
          f"Measured on {lat['transactions']} {lat['selection']}, one transaction at a time.", "",
          f"Machine: {machine.one_line(lat['machine'])}.", "",
          "| Measurement | p50 ms | p95 ms | p99 ms |", "|---|---|---|---|",
          f"| **Added by reason codes: SHAP step inside full scoring** | **{lat['added_ms']['p50']:.2f}** | "
          f"**{lat['added_ms']['p95']:.2f}** | **{lat['added_ms']['p99']:.2f}** |",
          *[f"| {name} | {lat[k]['p50']:.2f} | {lat[k]['p95']:.2f} | {lat[k]['p99']:.2f} |" for name, k in
            (("SHAP reason codes, one row on its own", "shap_call_ms"), ("Model predict_proba, one row", "model_predict_ms"),
             ("Full scoring with reason codes", "score_with_reasons_ms"),
             ("Full scoring without reason codes", "score_without_reasons_ms"))], "",
          f"Cross-check: scoring each transaction with and without reason codes (random order per pair) gives a "
          f"per-transaction difference of {pd_['median']:.2f} ms at the median (interquartile range {pd_['p25']:.2f} to "
          f"{pd_['p75']:.2f} ms).", "",
          "Full scoring includes pseudonymisation, feature building, the model, the rule engine and the audit write. On "
          "this machine its total varies by tens of milliseconds between runs, mostly in feature building and the rule "
          "engine, which are written for large batches and are slow for a single row (to be looked at with the Phase 5 "
          "load test). That noise is why the added latency is timed directly rather than as the difference of two totals. "
          "Explanations run only for step-up and block decisions, so allowed traffic pays nothing.", ""]
    (out_dir / "explainability.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    run()
