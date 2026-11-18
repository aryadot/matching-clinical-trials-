"""Step 6: evaluate the models the way an investigations team would.

  - PR-AUC: ROC-AUC looks good at a 0.1% positive rate almost regardless of
    the model, so precision and recall are the honest summary.
  - Capacity view: each day, investigators review the top ALERTS_PER_DAY
    alerts. Precision and recall are reported under that limit.
  - Recall by pattern: which laundering patterns get caught and which slip.
  - Cost based threshold: the threshold that minimizes review cost plus the
    cost of missed laundering, using COST_REVIEW and COST_MISSED.
  - Alerts to cases: alerts that share accounts are grouped into connected
    components, since investigators work cases, not single alerts.

Output: results/metrics.json, results/summary.md, results/pr_curve.png

Usage:
    python -m src.evaluate
"""

import json

import matplotlib
import networkx as nx
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, precision_recall_curve

from src import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def capacity_alerts(df, score_col, per_day):
    """Top `per_day` transactions by score within each calendar day."""
    return (df.with_columns(pl.col("timestamp").dt.date().alias("day"))
            .with_columns(pl.col(score_col).rank("ordinal", descending=True).over("day").alias("rank"))
            .filter(pl.col("rank") <= per_day))


def recall_by_pattern(df, alerted_ids):
    lab = df.filter(pl.col("is_laundering") == 1).with_columns(
        pl.col("tx_id").is_in(alerted_ids).alias("hit"),
        pl.col("pattern").fill_null("UNLABELED"))
    return {p: {"n": n, "recall": round(r, 4)} for p, n, r in
            lab.group_by("pattern").agg(pl.len(), pl.col("hit").mean())
            .sort("len", descending=True).iter_rows()}


def cost_threshold(y, s):
    """Sweep thresholds and pick the one with the lowest total cost."""
    best = None
    for thr in np.quantile(s, np.linspace(0.90, 0.99999, 400)):
        flag = s >= thr
        cost = config.COST_REVIEW * flag.sum() + config.COST_MISSED * ((~flag) & (y == 1)).sum()
        if best is None or cost < best[0]:
            tp = (flag & (y == 1)).sum()
            best = (cost, thr, int(flag.sum()), tp / max(flag.sum(), 1), tp / max(y.sum(), 1))
    cost, thr, n, prec, rec = best
    return {"threshold": float(thr), "alerts": n, "precision": round(float(prec), 4),
            "recall": round(float(rec), 4), "total_cost": float(cost)}


def alerts_to_cases(alerts, df):
    """Connect alerts that share an account; each connected component is a case."""
    g = nx.Graph()
    for tx_id, s, d in alerts.select("tx_id", "src", "dst").iter_rows():
        g.add_edge(("acct", s), ("acct", d))
    n_cases = nx.number_connected_components(g)

    attempts = df.filter(pl.col("attempt_id").is_not_null())
    hit = attempts.filter(pl.col("tx_id").is_in(alerts["tx_id"].to_list()))["attempt_id"].n_unique()
    total = attempts["attempt_id"].n_unique()
    return {"alerts": alerts.height, "cases": n_cases,
            "alerts_per_case": round(alerts.height / max(n_cases, 1), 2),
            "laundering_attempts_in_test": total,
            "attempts_with_at_least_one_alert": hit,
            "case_level_recall": round(hit / max(total, 1), 4)}


def main():
    df = pl.read_parquet(config.PROCESSED / "test_scores.parquet")
    y = df["is_laundering"].to_numpy()
    models = [c.removeprefix("score_") for c in df.columns if c.startswith("score_")]

    metrics, fig = {}, plt.figure(figsize=(6, 5))
    for m in models:
        s = df[f"score_{m}"].to_numpy()
        alerts = capacity_alerts(df, f"score_{m}", config.ALERTS_PER_DAY)
        ids = alerts["tx_id"].to_list()
        tp = int(alerts["is_laundering"].sum())
        metrics[m] = {
            "pr_auc": round(float(average_precision_score(y, s)), 4),
            "capacity": {"alerts_per_day": config.ALERTS_PER_DAY, "alerts": alerts.height,
                         "precision": round(tp / max(alerts.height, 1), 4),
                         "recall": round(tp / max(int(y.sum()), 1), 4)},
            "recall_by_pattern_at_capacity": recall_by_pattern(df, ids),
            "cost_threshold": cost_threshold(y, s),
            "cases_at_capacity": alerts_to_cases(alerts, df),
        }
        p, r, _ = precision_recall_curve(y, s)
        plt.plot(r, p, label=f"{m} (PR-AUC {metrics[m]['pr_auc']})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test period precision and recall")
    plt.legend()
    plt.tight_layout()
    fig.savefig(config.RESULTS / "pr_curve.png", dpi=150)

    metrics["test_laundering_rate"] = round(float(y.mean()), 5)
    (config.RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # A short markdown table to paste into the README.
    lines = ["| model | PR-AUC | precision @ capacity | recall @ capacity | alerts → cases | case recall |",
             "|---|---|---|---|---|---|"]
    for m in models:
        c, k = metrics[m]["capacity"], metrics[m]["cases_at_capacity"]
        lines.append(f"| {m} | {metrics[m]['pr_auc']} | {c['precision']} | {c['recall']} | "
                     f"{k['alerts']} → {k['cases']} | {k['case_level_recall']} |")
    lines += ["", "Recall by pattern at capacity:", "",
              "| pattern | n | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    patterns = metrics[models[0]]["recall_by_pattern_at_capacity"]
    for pat, v in patterns.items():
        lines.append(f"| {pat} | {v['n']} | " + " | ".join(
            str(metrics[m]["recall_by_pattern_at_capacity"].get(pat, {}).get("recall", "")) for m in models) + " |")
    (config.RESULTS / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
