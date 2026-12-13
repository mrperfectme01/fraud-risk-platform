"""Generate the Power BI Project (PBIP) for the dashboard from powerbi/data/*.csv.

  python powerbi/build_pbip.py

Writes powerbi/FraudRisk360.pbip plus its SemanticModel (tables, Power Query, DAX measures)
and Report (4 pages). Open the .pbip in Power BI Desktop, click Refresh, then File > Save as
.pbix if you want a single file.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
NAME = "FraudRisk360"

TABLES = ["fact_fraud_decisions", "fraud_kpi_daily", "control_effectiveness", "fact_leads",
          "campaign_lift", "model_metrics", "profile_fraud_by_type", "profile_fraud_by_amount_band",
          "profile_balance_anomalies", "profile_fraud_by_hour_of_day", "profile_dataset_overview"]
NO_SUMMARIZE = {"txn_key", "step", "day", "hour_of_day", "decile", "rank", "is_fraud", "converted",
                "isFraud", "isFlaggedFraud", "first_step", "last_step", "prior_campaign_success"}

PCT, INT, MONEY = "0.00%", "#,0", "#,0"
MEASURES = {
    "fact_fraud_decisions": [
        ("Total Transactions", "COUNTROWS ( fact_fraud_decisions )", INT),
        ("Fraud Transactions", "CALCULATE ( [Total Transactions], fact_fraud_decisions[is_fraud] = 1 )", INT),
        ("Legit Transactions", "CALCULATE ( [Total Transactions], fact_fraud_decisions[is_fraud] = 0 )", INT),
        ("Total Value", "SUM ( fact_fraud_decisions[amount] )", MONEY),
        ("Fraud Value", "CALCULATE ( [Total Value], fact_fraud_decisions[is_fraud] = 1 )", MONEY),
        ("Fraud Loss", 'CALCULATE ( [Total Value], fact_fraud_decisions[is_fraud] = 1, fact_fraud_decisions[decision] = "allow" ) + 0', MONEY),
        ("Fraud Value Blocked", 'CALCULATE ( [Total Value], fact_fraud_decisions[is_fraud] = 1, fact_fraud_decisions[decision] = "block" ) + 0', MONEY),
        ("Fraud Value Challenged", 'CALCULATE ( [Total Value], fact_fraud_decisions[is_fraud] = 1, fact_fraud_decisions[decision] = "step_up" ) + 0', MONEY),
        ("Fraud Loss Rate (bps)", "DIVIDE ( [Fraud Loss], [Total Value] ) * 10000", "0.000"),
        ("Fraud Interception Rate", 'DIVIDE ( CALCULATE ( [Fraud Transactions], fact_fraud_decisions[decision] <> "allow" ), [Fraud Transactions] )', PCT),
        ("False Decline Rate", 'DIVIDE ( CALCULATE ( [Legit Transactions], fact_fraud_decisions[decision] = "block" ), [Legit Transactions] )', PCT),
        ("Step-up Friction Rate", 'DIVIDE ( CALCULATE ( [Legit Transactions], fact_fraud_decisions[decision] = "step_up" ), [Legit Transactions] )', PCT),
        ("Block Precision", 'DIVIDE ( CALCULATE ( [Fraud Transactions], fact_fraud_decisions[decision] = "block" ), CALCULATE ( [Total Transactions], fact_fraud_decisions[decision] = "block" ) )', PCT),
    ],
    "fact_leads": [
        ("Leads", "COUNTROWS ( fact_leads )", INT),
        ("Conversions", "SUM ( fact_leads[converted] )", INT),
        ("Conversion Rate", "DIVIDE ( [Conversions], [Leads] )", PCT),
        ("Base Conversion Rate", "CALCULATE ( [Conversion Rate], ALL ( fact_leads ) )", PCT),
        ("Lift vs Base", "DIVIDE ( [Conversion Rate], [Base Conversion Rate] )", '0.00"x"'),
        ("Hot Leads", 'CALCULATE ( [Leads], fact_leads[priority] = "Hot" )', INT),
        ("Hot Lead Conversion Rate", 'CALCULATE ( [Conversion Rate], fact_leads[priority] = "Hot" )', PCT),
        ("Hot Lead Lift", "DIVIDE ( [Hot Lead Conversion Rate], [Base Conversion Rate] )", '0.00"x"'),
        ("Avg Propensity", "AVERAGE ( fact_leads[propensity] )", "0.000"),
    ],
}
COLUMN_FORMATS = {"precision": PCT, "fraud_recall": PCT, "legit_hit_rate": "0.0000%", "conversion_rate": PCT,
                  "cum_conversions_captured_pct": PCT, "cum_customers_pct": PCT, "false_decline_rate": PCT,
                  "propensity": "0.000", "lift": '0.00"x"', "amount": MONEY, "fraud_amount_hit": MONEY}

BASE_THEME = "CY26SU11"   # Power BI's built-in base theme, vendored in theme/base/
BLUE, ORANGE = "#257de0", "#f47230"
THEME = {"name": "Fraud Risk 360",
         "dataColors": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
         "background": "#ffffff", "foreground": "#191919", "tableAccent": "#257de0"}


def stable_id(*parts: str) -> str:
    """Deterministic GUID so regenerating the project gives clean diffs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "frp-pbip/" + "/".join(parts)))


# ----------------------------------------------------------------------------- semantic model
def column_types(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    out = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            out.append((c, "boolean", "type logical"))
        elif s.isna().all() or not pd.api.types.is_numeric_dtype(s):
            out.append((c, "string", "type text"))
        elif pd.api.types.is_integer_dtype(s):
            out.append((c, "int64", "Int64.Type"))
        else:
            out.append((c, "double", "type number"))
    return out


def table_def(name: str) -> dict:
    df = pd.read_csv(DATA / f"{name}.csv")
    types = column_types(df)
    transforms = ", ".join(f'{{"{c}", {m}}}' for c, _, m in types)
    m = (f'let\n    Source = Csv.Document(File.Contents(DataFolder & "\\{name}.csv"), '
         f'[Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),\n'
         f'    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),\n'
         f'    Typed = Table.TransformColumnTypes(Promoted, {{{transforms}}}, "en-US")\nin\n    Typed')
    cols = []
    for c, dt, _ in types:
        col = {"name": c, "dataType": dt, "sourceColumn": c, "lineageTag": stable_id(name, c),
               "summarizeBy": "none" if (dt == "string" or c in NO_SUMMARIZE) else "sum"}
        if c in COLUMN_FORMATS:
            col["formatString"] = COLUMN_FORMATS[c]
        cols.append(col)
    t = {"name": name, "lineageTag": stable_id(name), "columns": cols,
         "partitions": [{"name": name, "mode": "import", "source": {"type": "m", "expression": m}}]}
    if name in MEASURES:
        t["measures"] = [{"name": n, "expression": e, "formatString": f, "lineageTag": stable_id(name, "measure", n)}
                         for n, e, f in MEASURES[name]]
    return t


def model_bim() -> dict:
    folder = str(DATA)   # M strings have no backslash escapes; json.dumps handles the JSON layer
    return {"compatibilityLevel": 1567, "model": {
        "culture": "en-US",
        "defaultPowerBIDataSourceVersion": "powerBI_V3",
        "sourceQueryCulture": "en-US",
        "dataAccessOptions": {"legacyRedirects": True, "returnErrorValuesAsNull": True},
        "tables": [table_def(t) for t in TABLES],
        "expressions": [{"name": "DataFolder", "kind": "m", "lineageTag": stable_id("DataFolder"),
                         "expression": f'"{folder}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]'}],
        "annotations": [{"name": "PBI_QueryOrder", "value": json.dumps(["DataFolder"] + TABLES)}],
    }}


# ----------------------------------------------------------------------------- report
def lit(v) -> dict:
    return {"expr": {"Literal": {"Value": v}}}


def F(table: str, prop: str, kind: str = "col") -> tuple:
    """Field reference: kind = col (grouping column), sum (aggregated column) or measure."""
    return (table, prop, kind)


class Page:
    def __init__(self, display_name: str, ordinal: int):
        self.name = "ReportSection" + stable_id("page", display_name).replace("-", "")[:20]
        self.display_name, self.ordinal, self.visuals = display_name, ordinal, []

    def _add(self, x, y, w, h, single: dict) -> None:
        cfg = {"name": stable_id("visual", self.display_name, str(len(self.visuals))).replace("-", "")[:20],
               "layouts": [{"id": 0, "position": {"x": x, "y": y, "z": len(self.visuals) * 1000,
                                                  "width": w, "height": h, "tabOrder": len(self.visuals) * 1000}}],
               "singleVisual": single}
        self.visuals.append({"x": x, "y": y, "z": len(self.visuals) * 1000, "width": w, "height": h,
                             "config": json.dumps(cfg), "filters": "[]"})

    def text(self, x, y, w, h, value: str, size: str = "20pt", bold: bool = True, color: str = "#191919"):
        style = {"fontSize": size, "color": color} | ({"fontWeight": "bold"} if bold else {})
        self._add(x, y, w, h, {"visualType": "textbox", "drillFilterOtherVisuals": True, "objects": {
            "general": [{"properties": {"paragraphs": [{"textRuns": [{"value": value, "textStyle": style}]}]}}]}})

    def visual(self, vtype: str, x, y, w, h, roles: dict, title: str | None = None, color: str | None = None,
               labels: bool = False, order_by: tuple | None = None, extra_objects: dict | None = None):
        aliases, frm, select, projections = {}, [], [], {}

        def expr(field):
            table, prop, kind = field
            if table not in aliases:
                aliases[table] = f"t{len(aliases)}"
                frm.append({"Name": aliases[table], "Entity": table, "Type": 0})
            src = {"SourceRef": {"Source": aliases[table]}}
            if kind == "measure":
                return {"Measure": {"Expression": src, "Property": prop}}, f"{table}.{prop}"
            col = {"Column": {"Expression": src, "Property": prop}}
            if kind == "sum":
                return {"Aggregation": {"Expression": col, "Function": 0}}, f"Sum({table}.{prop})"
            return col, f"{table}.{prop}"

        for role, fields in roles.items():
            projections[role] = []
            for fld in fields:
                e, ref = expr(fld)
                if all(s["Name"] != ref for s in select):
                    select.append(e | {"Name": ref})
                p = {"queryRef": ref}
                if role in ("Category", "Values") and vtype not in ("card", "tableEx"):
                    p["active"] = True
                projections[role].append(p)
        query = {"Version": 2, "From": frm, "Select": select}
        if order_by:
            e, _ = expr(order_by[0])
            query["OrderBy"] = [{"Direction": order_by[1], "Expression": e}]
        objects = dict(extra_objects or {})
        if color:
            objects["dataPoint"] = [{"properties": {"fill": {"solid": {"color": lit(f"'{color}'")}}}}]
        if labels:
            objects["labels"] = [{"properties": {"show": lit("true")}}]
        single = {"visualType": vtype, "projections": projections, "prototypeQuery": query,
                  "drillFilterOtherVisuals": True, "objects": objects}
        if title:
            single["vcObjects"] = {"title": [{"properties": {"show": lit("true"), "text": lit(f"'{title}'")}}]}
        self._add(x, y, w, h, single)

    def card(self, x, y, w, h, field):
        self.visual("card", x, y, w, h, {"Values": [field]})

    def slicer(self, x, y, w, h, field, title):
        self.visual("slicer", x, y, w, h, {"Values": [field]}, title=title,
                    extra_objects={"data": [{"properties": {"mode": lit("'Dropdown'")}}],
                                   "header": [{"properties": {"show": lit("false")}}]})

    def section(self) -> dict:
        return {"name": self.name, "displayName": self.display_name, "displayOption": 1, "ordinal": self.ordinal,
                "width": 1280, "height": 720, "config": "{}", "filters": "[]", "visualContainers": self.visuals}


def cards_row(page: Page, fields: list, y=96, h=104):
    gap, x0, total = 16, 24, 1232
    w = (total - gap * (len(fields) - 1)) // len(fields)
    for i, f in enumerate(fields):
        page.card(x0 + i * (w + gap), y, w, h, f)


def report() -> dict:
    FD, LD = "fact_fraud_decisions", "fact_leads"
    pages = []

    p = Page("Fraud Risk Overview", 0)
    p.text(24, 4, 900, 58, "Fraud Risk Overview")
    p.text(24, 54, 1000, 38, "Out-of-time test period of PaySim, scored by the model + RBI-mapped rule engine",
           size="11pt", bold=False, color="#666666")
    p.slicer(1056, 12, 200, 72, F(FD, "type"), "Transaction type")
    cards_row(p, [F(FD, "Fraud Loss", "measure"), F(FD, "Fraud Value Blocked", "measure"),
                  F(FD, "Fraud Interception Rate", "measure"), F(FD, "False Decline Rate", "measure"),
                  F(FD, "Step-up Friction Rate", "measure")])
    p.visual("lineChart", 24, 220, 800, 480,
             {"Category": [F(FD, "day")], "Y": [F(FD, "Fraud Value Blocked", "measure"), F(FD, "Fraud Loss", "measure")]},
             title="Fraud value by simulated day: blocked vs lost")
    p.visual("tableEx", 840, 220, 416, 480,
             {"Values": [F(FD, "outcome"), F(FD, "Total Transactions", "measure"), F(FD, "Total Value", "measure")]},
             title="Decision outcomes")
    pages.append(p)

    p = Page("Fraud Patterns (SQL)", 1)
    p.text(24, 4, 1000, 58, "Fraud Patterns: SQL profiling of 6.36M transactions")
    p.visual("clusteredBarChart", 24, 72, 608, 310,
             {"Category": [F("profile_fraud_by_type", "type")], "Y": [F("profile_fraud_by_type", "fraud_count", "sum")]},
             title="Fraud count by transaction type", color=BLUE, labels=True,
             order_by=(F("profile_fraud_by_type", "fraud_count", "sum"), 2))
    p.visual("clusteredColumnChart", 648, 72, 608, 310,
             {"Category": [F("profile_fraud_by_amount_band", "amount_band")],
              "Y": [F("profile_fraud_by_amount_band", "fraud_rate_pct", "sum")]},
             title="Fraud rate % by amount band (TRANSFER + CASH_OUT)", color=BLUE, labels=True)
    p.visual("lineChart", 24, 398, 608, 302,
             {"Category": [F("profile_fraud_by_hour_of_day", "hour_of_day")],
              "Y": [F("profile_fraud_by_hour_of_day", "fraud_rate_pct", "sum")]},
             title="Fraud rate % by hour of day", color=BLUE)
    p.visual("tableEx", 648, 398, 608, 302,
             {"Values": [F("profile_balance_anomalies", c) for c in
                         ["anomaly", "txns_flagged", "frauds_flagged", "fraud_rate_when_flagged_pct", "share_of_all_fraud_pct"]]},
             title="Balance anomalies (TRANSFER + CASH_OUT)")
    pages.append(p)

    p = Page("Controls & Compliance", 2)
    p.text(24, 4, 1000, 58, "Controls & Compliance")
    p.text(24, 54, 1200, 38, "Each control is mapped to the RBI Master Direction on Digital Payment Security Controls (2021); "
           "every decision is written to a hash-chained audit trail", size="11pt", bold=False, color="#666666")
    p.visual("tableEx", 24, 92, 1232, 330,
             {"Values": [F("control_effectiveness", c) for c in
                         ["control_id", "control", "action", "rbi_area", "hits", "fraud_hits", "legit_hits",
                          "precision", "fraud_recall"]]},
             title="Control effectiveness on the test period",
             order_by=(F("control_effectiveness", "control_id"), 1))
    p.visual("clusteredBarChart", 24, 438, 608, 262,
             {"Category": [F("control_effectiveness", "control")], "Y": [F("control_effectiveness", "fraud_recall", "sum")]},
             title="Share of fraud each control catches", color=BLUE, labels=True,
             order_by=(F("control_effectiveness", "fraud_recall", "sum"), 2))
    p.visual("clusteredBarChart", 648, 438, 608, 262,
             {"Category": [F("control_effectiveness", "control")], "Y": [F("control_effectiveness", "legit_hit_rate", "sum")]},
             title="Customer friction: share of legit traffic each control hits", color=BLUE, labels=True,
             order_by=(F("control_effectiveness", "legit_hit_rate", "sum"), 2))
    pages.append(p)

    p = Page("Customer 360 & Cross-sell", 3)
    p.text(24, 4, 900, 58, "Customer 360: Cross-sell Leads")
    p.text(24, 54, 1000, 38, "Term-deposit propensity on UCI Bank Marketing (45,211 customers), out-of-fold scores",
           size="11pt", bold=False, color="#666666")
    p.slicer(1056, 12, 200, 72, F(LD, "priority"), "Lead priority")
    cards_row(p, [F(LD, "Leads", "measure"), F(LD, "Base Conversion Rate", "measure"), F(LD, "Hot Leads", "measure"),
                  F(LD, "Hot Lead Conversion Rate", "measure"), F(LD, "Hot Lead Lift", "measure")])
    p.visual("clusteredColumnChart", 24, 220, 400, 480,
             {"Category": [F("campaign_lift", "decile")], "Y": [F("campaign_lift", "conversion_rate", "sum")]},
             title="Conversion rate by propensity decile (hold-out)", color=BLUE, labels=True)
    p.visual("lineChart", 440, 220, 400, 480,
             {"Category": [F("campaign_lift", "decile")], "Y": [F("campaign_lift", "cum_conversions_captured_pct", "sum")]},
             title="Cumulative conversions captured (gains)", color=BLUE, labels=True)
    p.visual("tableEx", 856, 220, 400, 480,
             {"Values": [F(LD, c) for c in ["rank", "customer_ref", "age_band", "propensity", "priority"]]},
             title="Ranked leads for relationship managers", order_by=(F(LD, "rank"), 1))
    pages.append(p)

    cfg = {"version": "5.43", "activeSectionIndex": int(os.environ.get("PBI_ACTIVE_PAGE", 0)), "defaultDrillFilterOtherVisuals": True,
           "themeCollection": {"baseTheme": {"name": BASE_THEME, "version": "5.43", "type": 2}},
           "settings": {"useNewFilterPaneExperience": True, "allowChangeFilterTypes": True}}
    return {"config": json.dumps(cfg), "layoutOptimization": 0,
            "resourcePackages": [{"resourcePackage": {
                "name": "SharedResources", "type": 2, "disabled": False,
                "items": [{"name": BASE_THEME, "path": f"BaseThemes/{BASE_THEME}.json", "type": 202}]}}],
            "sections": [pg.section() for pg in pages]}


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main() -> None:
    if not (DATA / "fact_fraud_decisions.csv").exists():
        raise SystemExit("powerbi/data is empty: run `python -m frp.pipeline` first")
    sm, rp = HERE / f"{NAME}.SemanticModel", HERE / f"{NAME}.Report"
    write(HERE / f"{NAME}.pbip", {"version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
                                  "settings": {"enableAutoRecovery": True}})
    write(sm / "definition.pbism", {"version": "1.0", "settings": {}})
    write(sm / "model.bim", model_bim())
    write(rp / "definition.pbir", {"version": "1.0", "datasetReference": {
        "byPath": {"path": f"../{NAME}.SemanticModel"}, "byConnection": None}})
    write(rp / "report.json", report())
    theme_dst = rp / "StaticResources" / "SharedResources" / "BaseThemes" / f"{BASE_THEME}.json"
    theme_dst.parent.mkdir(parents=True, exist_ok=True)
    theme_dst.write_bytes((HERE / "theme" / "base" / f"{BASE_THEME}.json").read_bytes())
    write(HERE / "theme" / "fraud_risk_theme.json", THEME)
    print(f"Wrote {HERE / (NAME + '.pbip')}  (data folder: {DATA})")


if __name__ == "__main__":
    main()
