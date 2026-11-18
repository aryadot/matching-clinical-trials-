"""Check: how much of each model's score depends on payment format?

Payment format is the top feature in both models (42 to 62% of gain). In
IBM's simulator, laundering may use some payment formats far more than normal
activity does, which would not carry over to real bank data. This retrains
both models with and without that one feature and compares test results, so
the table vs graph claim can be judged on its own.

Output: results/ablation.json and results/ablation.md

Usage:
    python -m src.ablation
"""

import json

import polars as pl
from sklearn.metrics import average_precision_score

from src import config
from src.evaluate import capacity_alerts
from src.features import GRAPH_FEATURES, TABLE_FEATURES
from src.train import fit

DROP = "payment_format_code"

RUNS = {
    "table": TABLE_FEATURES,
    "table_no_format": [c for c in TABLE_FEATURES if c != DROP],
    "table_graph": TABLE_FEATURES + GRAPH_FEATURES,
    "table_graph_no_format": [c for c in TABLE_FEATURES if c != DROP] + GRAPH_FEATURES,
}


def main():
    df = pl.read_parquet(config.PROCESSED / "features.parquet")
    test = df.filter(pl.col("split") == "test")
    y = test["is_laundering"].to_numpy()
    base = test.select("tx_id", "timestamp", "is_laundering")

    results = {}
    for name, cols in RUNS.items():
        print(f"\ntraining {name} ({len(cols)} features)")
        model = fit(df, cols)
        score = model.predict_proba(test.select(cols).to_numpy().astype("float32"))[:, 1]
        scored = base.with_columns(pl.Series("score", score))
        alerts = capacity_alerts(scored, "score", config.ALERTS_PER_DAY)
        tp = int(alerts["is_laundering"].sum())
        results[name] = {
            "features": len(cols),
            "pr_auc": round(float(average_precision_score(y, score)), 4),
            "precision_at_capacity": round(tp / max(alerts.height, 1), 4),
            "recall_at_capacity": round(tp / max(int(y.sum()), 1), 4),
        }
        print(results[name])

    # How much the graph features add, with and without payment format.
    for suffix in ("", "_no_format"):
        t, g = results[f"table{suffix}"], results[f"table_graph{suffix}"]
        results[f"graph_lift{suffix or '_with_format'}"] = {
            "pr_auc_ratio": round(g["pr_auc"] / max(t["pr_auc"], 1e-9), 2),
            "precision_at_capacity_points": round(g["precision_at_capacity"] - t["precision_at_capacity"], 4),
        }

    (config.RESULTS / "ablation.json").write_text(json.dumps(results, indent=2))
    lines = ["| model | features | PR-AUC | precision @ capacity | recall @ capacity |",
             "|---|---|---|---|---|"]
    for name in RUNS:
        r = results[name]
        lines.append(f"| {name} | {r['features']} | {r['pr_auc']} | {r['precision_at_capacity']} | "
                     f"{r['recall_at_capacity']} |")
    lines += ["", f"Graph lift with payment format: {results['graph_lift_with_format']}",
              f"Graph lift without payment format: {results['graph_lift_no_format']}"]
    (config.RESULTS / "ablation.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
