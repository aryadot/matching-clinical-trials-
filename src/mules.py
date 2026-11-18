"""Step 4: find mule accounts, the accounts that receive dirty money and quickly
pass it on.

Two ways to rank accounts are compared:

  1. Betweenness centrality: accounts that sit on many shortest paths. This is
     the textbook "bridge" idea, but payment processors, payroll accounts and
     large merchants are bridges too, so it should produce many false alarms.

  2. Pass through score, based on how mules behave:
       - money in is close to money out
       - money leaves soon after it arrives (short holding time)
       - many distinct senders pay in

Ground truth: an account counts as involved if it sent or received at least
one laundering transaction in the period.

Output: results/mules.json and results/mules_top.csv

Usage:
    python -m src.mules --split test
"""

import argparse
import json

import networkx as nx
import polars as pl

from src import config


def account_behavior(tx):
    out = tx.group_by(pl.col("src").alias("acct")).agg(
        pl.len().alias("n_out"), pl.col("amount_paid").sum().alias("out_sum"),
        pl.col("dst").n_unique().alias("n_receivers"))
    inc = tx.group_by(pl.col("dst").alias("acct")).agg(
        pl.len().alias("n_in"), pl.col("amount_received").sum().alias("in_sum"),
        pl.col("src").n_unique().alias("n_senders"))

    # Holding time: for each payment out, hours since the account last received money.
    pay_out = tx.select(pl.col("src").alias("acct"), "timestamp").sort("timestamp")
    recv = tx.select(pl.col("dst").alias("acct"), pl.col("timestamp").alias("last_in")).sort("last_in")
    hold = (pay_out.join_asof(recv, left_on="timestamp", right_on="last_in", by="acct", strategy="backward",
                              check_sortedness=False)
            .with_columns(((pl.col("timestamp") - pl.col("last_in")).dt.total_minutes() / 60).alias("hold_h"))
            .group_by("acct").agg(pl.col("hold_h").median().alias("median_hold_h")))

    acc = (out.join(inc, on="acct", how="full", coalesce=True)
           .join(hold, on="acct", how="left")
           .fill_null(0))
    return acc.with_columns(
        (pl.min_horizontal("in_sum", "out_sum") / pl.max_horizontal("in_sum", "out_sum").clip(lower_bound=1e-9))
        .alias("in_out_balance"),
        (pl.col("n_in") + pl.col("n_out")).alias("volume"),
    ).with_columns(
        # Balance matters most; many senders and quick turnaround push the score up.
        (pl.col("in_out_balance")
         * (1 + pl.col("n_senders")).log()
         / (1 + pl.col("median_hold_h") / 24))
        .alias("pass_through_score")
    )


def betweenness(tx, k):
    edges = tx.group_by("src", "dst").agg(pl.len())
    g = nx.DiGraph()
    g.add_edges_from((s, d) for s, d, _ in edges.iter_rows())
    k = min(k, g.number_of_nodes())
    bc = nx.betweenness_centrality(g, k=k, seed=0)  # sampled, exact is too slow
    return pl.DataFrame({"acct": list(bc.keys()), "betweenness": list(bc.values())})


def precision_at(ranked, label_col, ks):
    return {f"p@{k}": round(float(ranked.head(k)[label_col].mean()), 4) for k in ks if k <= ranked.height}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--k-sample", type=int, default=100, help="nodes sampled for betweenness (raise for accuracy, costs time)")
    args = p.parse_args()

    tx = pl.read_parquet(config.PROCESSED / "transactions.parquet").filter(pl.col("split") == args.split)
    dirty = tx.filter(pl.col("is_laundering") == 1)
    involved = set(dirty["src"].to_list()) | set(dirty["dst"].to_list())

    acc = account_behavior(tx).join(betweenness(tx, args.k_sample), on="acct", how="left").fill_null(0)
    acc = acc.with_columns(pl.col("acct").is_in(list(involved)).cast(pl.Int8).alias("involved"))

    # Only accounts that both receive and send can be pass through mules.
    candidates = acc.filter((pl.col("n_in") > 0) & (pl.col("n_out") > 0))
    ks = [50, 100, 500, 1000]
    by_bc = candidates.sort("betweenness", descending=True)
    by_pt = candidates.sort("pass_through_score", descending=True)

    # How many of each method's top 100 false alarms are very high volume
    # accounts (top 1% by transaction count): the processors and merchants.
    vol_cut = acc["volume"].quantile(0.99)
    def high_volume_false_alarms(ranked):
        top = ranked.head(100)
        return int(top.filter((pl.col("involved") == 0) & (pl.col("volume") >= vol_cut)).height)

    result = {
        "split": args.split,
        "accounts": acc.height,
        "candidates_in_and_out": candidates.height,
        "involved_rate_among_candidates": round(float(candidates["involved"].mean()), 4),
        "betweenness": precision_at(by_bc, "involved", ks)
                       | {"high_volume_false_alarms_in_top100": high_volume_false_alarms(by_bc)},
        "pass_through": precision_at(by_pt, "involved", ks)
                        | {"high_volume_false_alarms_in_top100": high_volume_false_alarms(by_pt)},
        "high_volume_cutoff_tx": float(vol_cut),
    }
    (config.RESULTS / f"mules_{args.split}.json").write_text(json.dumps(result, indent=2))
    by_pt.head(200).write_csv(config.RESULTS / f"mules_top_{args.split}.csv")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
