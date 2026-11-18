"""Step 2: build features for every transaction, in two groups.

Table features look only at the transaction itself:
    amount, round amounts, currency mismatch, payment format, time of day.

Graph features look at the accounts' recent behavior in the network:
    recent payment counts and volume on each side, how many new counterparties
    each side picked up recently (fan in and fan out), how much money reached
    the sender just before it paid out (pass through), and PageRank on the
    training graph.

Every window looks backward from the transaction's time, so no feature uses
information from the future. PageRank is computed on the training period only
for the same reason.

Memory: accounts are mapped to integer ids and each window is computed with
numeric columns only, one at a time, so the full HI-Small file fits on a laptop.

Output: data/processed/features.parquet

Usage:
    python -m src.features
"""

import gc

import numpy as np
import polars as pl
import scipy.sparse as sp

from src import config

TABLE_FEATURES = ["log_amount", "round_100", "round_1000", "currency_mismatch",
                  "same_bank", "self_transfer", "hour", "weekday", "payment_format_code"]


def table_features(tx):
    return tx.select(
        "tx_id",
        pl.col("amount_paid").log1p().alias("log_amount"),
        ((pl.col("amount_paid") % 100) == 0).cast(pl.Int8).alias("round_100"),
        ((pl.col("amount_paid") % 1000) == 0).cast(pl.Int8).alias("round_1000"),
        (pl.col("receiving_currency") != pl.col("payment_currency")).cast(pl.Int8).alias("currency_mismatch"),
        (pl.col("from_bank") == pl.col("to_bank")).cast(pl.Int8).alias("same_bank"),
        (pl.col("src") == pl.col("dst")).cast(pl.Int8).alias("self_transfer"),
        pl.col("timestamp").dt.hour().cast(pl.Int8).alias("hour"),
        pl.col("timestamp").dt.weekday().cast(pl.Int8).alias("weekday"),
        pl.col("payment_format").rank("dense").cast(pl.Int16).alias("payment_format_code"),
    )


def account_ids(tx):
    """Map text account ids to integers; text columns are the main memory cost."""
    accts = pl.concat([tx["src"], tx["dst"]]).unique().sort()
    mapping = pl.DataFrame({"acct": accts, "aid": pl.arange(0, accts.len(), eager=True, dtype=pl.UInt32)})
    return (tx.select("tx_id", "timestamp", "src", "dst", "amount_paid", "amount_received", "split")
            .join(mapping.rename({"acct": "src", "aid": "s"}), on="src", how="left")
            .join(mapping.rename({"acct": "dst", "aid": "d"}), on="dst", how="left")
            .drop("src", "dst"))


def mark_new_counterparty(events, period):
    """Flag events where the account had no contact with this counterparty in
    the previous `period`. Summing the flag over a window counts new
    counterparties, which is what fan in and fan out patterns create."""
    gap = pl.duration(**{_unit(period): _num(period)})
    return (events.sort("acct", "cp", "timestamp")
            .with_columns(pl.col("timestamp").shift(1).over("acct", "cp").alias("prev"))
            .with_columns((pl.col("prev").is_null() | ((pl.col("timestamp") - pl.col("prev")) > gap))
                          .cast(pl.Int32).alias("new_cp"))
            .drop("prev", "cp"))


def _num(period):
    return int(period[:-1])


def _unit(period):
    return {"d": "days", "h": "hours"}[period[-1]]


def window_stats(events, queries, period, prefix):
    """For each query (tx_id, acct, timestamp), sum the account's events in the
    window (timestamp - period, timestamp]: count, amount, new counterparties.

    Queries are stacked onto the events as zero rows so every query gets an
    exact backward window even when the account had no event at that moment.
    """
    ev = events.with_columns(pl.lit(1, dtype=pl.Int32).alias("is_event"),
                             pl.lit(None, dtype=pl.UInt32).alias("tx_id"))
    q = queries.with_columns(pl.lit(0.0).alias("amt"), pl.lit(0, dtype=pl.Int32).alias("new_cp"),
                             pl.lit(0, dtype=pl.Int32).alias("is_event"))
    combined = pl.concat([ev.select(q.columns), q], how="vertical_relaxed").sort("acct", "timestamp")

    roll = dict(by="timestamp", window_size=period, closed="right")
    out = combined.with_columns(
        pl.col("is_event").rolling_sum_by(**roll).over("acct").alias(f"{prefix}_count"),
        pl.col("amt").rolling_sum_by(**roll).over("acct").alias(f"{prefix}_sum"),
        pl.col("new_cp").rolling_sum_by(**roll).over("acct").alias(f"{prefix}_new_cp"),
    ).filter(pl.col("is_event") == 0)
    return out.select("tx_id", f"{prefix}_count", f"{prefix}_sum", f"{prefix}_new_cp")


def graph_features(tx):
    """tx here has integer account ids s (sender) and d (receiver)."""
    out_ev = tx.select(pl.col("s").alias("acct"), pl.col("d").alias("cp"), "timestamp",
                       pl.col("amount_paid").alias("amt"))
    in_ev = tx.select(pl.col("d").alias("acct"), pl.col("s").alias("cp"), "timestamp",
                      pl.col("amount_received").alias("amt"))
    as_sender = tx.select("tx_id", pl.col("s").alias("acct"), "timestamp")
    as_receiver = tx.select("tx_id", pl.col("d").alias("acct"), "timestamp")

    specs = [
        # name prefix, events, query side, window, new counterparty memory
        ("snd_out_7d", out_ev, as_sender, config.GRAPH_WINDOW),      # fan out
        ("snd_out_1d", out_ev, as_sender, config.VELOCITY_WINDOW),   # velocity
        ("snd_in_3d", in_ev, as_sender, config.PASS_THROUGH_WINDOW),  # money in before paying out
        ("snd_out_3d", out_ev, as_sender, config.PASS_THROUGH_WINDOW),
        ("rcv_in_7d", in_ev, as_receiver, config.GRAPH_WINDOW),      # fan in
        ("rcv_in_1d", in_ev, as_receiver, config.VELOCITY_WINDOW),
    ]
    feats = tx.select("tx_id")
    for prefix, ev, q, period in specs:
        part = window_stats(mark_new_counterparty(ev, period), q, period, prefix)
        feats = feats.join(part, on="tx_id", how="left")
        del part
        gc.collect()
        print(f"  {prefix} done")

    feats = feats.with_columns(
        # Close to 1 means the sender passed on about what it just received.
        (pl.min_horizontal("snd_in_3d_sum", "snd_out_3d_sum")
         / pl.max_horizontal("snd_in_3d_sum", "snd_out_3d_sum").clip(lower_bound=1e-9))
        .alias("snd_pass_through_3d"),
    ).drop("snd_out_3d_count", "snd_out_3d_new_cp", "snd_out_3d_sum")
    return feats


def pagerank_features(tx, n_accounts, alpha=0.85, iters=60):
    """PageRank on the training period graph, edges weighted by transaction
    count. Sparse power iteration keeps memory low on millions of edges."""
    edges = (tx.filter(pl.col("split") == "train").group_by("s", "d").agg(pl.len().alias("w")))
    s, d, w = (edges[c].to_numpy() for c in ("s", "d", "w"))
    m = sp.csr_matrix((w.astype(np.float64), (s, d)), shape=(n_accounts, n_accounts))
    out_w = np.asarray(m.sum(axis=1)).ravel()
    inv = np.divide(1.0, out_w, out=np.zeros_like(out_w), where=out_w > 0)
    p = sp.diags(inv) @ m                                   # row normalized transitions
    r = np.full(n_accounts, 1.0 / n_accounts)
    dangling = out_w == 0
    for _ in range(iters):
        r = alpha * (p.T @ r + r[dangling].sum() / n_accounts) + (1 - alpha) / n_accounts
    r = r * n_accounts  # rescale so a typical account is near 1
    return tx.select("tx_id",
                     pl.Series("snd_pagerank", r[tx["s"].to_numpy()]),
                     pl.Series("rcv_pagerank", r[tx["d"].to_numpy()]))


def main():
    tx_full = pl.read_parquet(config.PROCESSED / "transactions.parquet")
    table = table_features(tx_full)
    print("table features done")

    tx = account_ids(tx_full)
    n_accounts = int(max(tx["s"].max(), tx["d"].max())) + 1
    del tx_full
    gc.collect()

    graph = graph_features(tx)
    graph = graph.with_columns(pl.exclude("tx_id").cast(pl.Float32))
    pr = pagerank_features(tx, n_accounts)
    print("pagerank done")

    # Keep only the columns later steps use, and store features as 32 bit
    # numbers; together that roughly halves the file and the memory to train.
    keep = ["tx_id", "timestamp", "src", "dst", "amount_paid", "is_laundering", "pattern", "attempt_id", "split"]
    base = pl.read_parquet(config.PROCESSED / "transactions.parquet", columns=keep)
    out = base.join(table, on="tx_id", how="left").join(graph, on="tx_id", how="left").join(pr, on="tx_id", how="left")
    out = out.with_columns(pl.col(GRAPH_FEATURES).cast(pl.Float32), pl.col("log_amount").cast(pl.Float32))
    out.write_parquet(config.PROCESSED / "features.parquet")
    print(f"saved {out.height:,} rows, {len(TABLE_FEATURES)} table and {len(GRAPH_FEATURES)} graph features")


GRAPH_FEATURES = [
    "snd_out_7d_count", "snd_out_7d_sum", "snd_out_7d_new_cp",
    "snd_out_1d_count", "snd_out_1d_sum", "snd_out_1d_new_cp",
    "snd_in_3d_count", "snd_in_3d_sum", "snd_in_3d_new_cp",
    "rcv_in_7d_count", "rcv_in_7d_sum", "rcv_in_7d_new_cp",
    "rcv_in_1d_count", "rcv_in_1d_sum", "rcv_in_1d_new_cp",
    "snd_pass_through_3d", "snd_pagerank", "rcv_pagerank",
]

if __name__ == "__main__":
    main()
