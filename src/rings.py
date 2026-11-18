"""Step 3: find laundering rings, meaning money that travels in a loop back to
where it started.

A naive search for every cycle in the graph is both too slow and full of
coincidences. A laundering ring has two extra conditions:
  - each hop happens after the previous one (time ordered)
  - the whole loop closes within a short window (CYCLE_WINDOW_DAYS)
  - each hop's dollar amount stays close to the previous hop's (CYCLE_HOP_RATIO)

Starting from each transaction u -> v at time t, the search follows v's later
payments, hop by hop, looking for a path back to u before t + window.

This is a retrospective detector: it needs up to CYCLE_WINDOW_DAYS of
activity after a transaction to see the loop close. It fits a batch review
that runs with that delay, not a real time score, so it is evaluated on its
own here rather than fed into the real time model.

Run it twice, with and without the amount rule, to show how many loops are
coincidence when only structure is used.

Output: data/processed/rings_<split>_<tag>.parquet and results/rings_<split>_<tag>.json

Usage:
    python -m src.rings --split all
    python -m src.rings --split all --no-amount-filter

Cycles take days to complete and the test period is short, so a split level
search cuts many in half; "all" runs the review over the whole period.
"""

import argparse
import bisect
import json
import time
from collections import defaultdict

import polars as pl

from src import config


def build_adjacency(tx):
    """account -> (sorted times, list of (time, dst, tx_id)) for fast lookups."""
    adj = defaultdict(list)
    for tx_id, src, dst, ts in tx.select("tx_id", "src", "dst", "ts").iter_rows():
        adj[src].append((ts, dst, tx_id))
    times = {}
    for acct, edges in adj.items():
        edges.sort()
        times[acct] = [e[0] for e in edges]
    return adj, times


def find_rings(tx, window_s, max_hops, max_branch, hop_ratio=None, max_expansions=5000):
    adj, times = build_adjacency(tx)
    amount = dict(tx.select("tx_id", pl.col("amount_usd").fill_null(pl.col("amount_paid"))).iter_rows())

    # An account can only close a ring if it receives money later on, so keep
    # each account's incoming times to skip hopeless starting points.
    incoming = defaultdict(list)
    for dst, ts in tx.select("dst", "ts").iter_rows():
        incoming[dst].append(ts)
    for v in incoming.values():
        v.sort()

    rings, seen = [], set()
    for tx_id, u, v, t in tx.select("tx_id", "src", "dst", "ts").iter_rows():
        if u == v:
            continue
        deadline = t + window_s
        inc = incoming.get(u, [])
        i = bisect.bisect_left(inc, t)
        if i >= len(inc) or inc[i] > deadline:
            continue  # u never receives again inside the window

        # Depth first search over time ordered paths starting at v.
        stack = [(v, t, [tx_id], {u, v})]
        expansions = 0
        while stack and expansions < max_expansions:
            node, now, path, visited = stack.pop()
            expansions += 1
            if node not in adj:
                continue
            start = bisect.bisect_left(times[node], now)
            for ts, nxt, eid in adj[node][start:start + max_branch]:
                if ts > deadline:
                    break
                if eid in path:
                    continue
                # Laundered money keeps a similar dollar amount from one hop to
                # the next, shrinking a little with fees. Comparing with the
                # previous hop (not the first) allows gradual shrinkage over
                # long loops while rejecting sudden jumps.
                if hop_ratio is not None:
                    r = amount[eid] / amount[path[-1]]
                    if r < hop_ratio[0] or r > hop_ratio[1]:
                        continue
                if nxt == u and len(path) + 1 <= max_hops:
                    key = frozenset(path + [eid])
                    if key not in seen:
                        seen.add(key)
                        rings.append(path + [eid])
                elif nxt not in visited and len(path) + 1 < max_hops:
                    stack.append((nxt, ts, path + [eid], visited | {nxt}))
    return rings


def cycle_attempts(df, max_hops, window_s):
    """Per labeled CYCLE attempt: whether it could be found at all (time
    ordered, closes the loop, within the hop and time limits) and whether the
    detector found it."""
    rows = []
    for (aid,), g in df.filter(pl.col("pattern") == "CYCLE").group_by(["attempt_id"]):
        g = g.sort("timestamp")
        src, dst = g["src"].to_list(), g["dst"].to_list()
        detectable = (all(dst[i] == src[i + 1] for i in range(len(src) - 1))
                      and dst[-1] == src[0] and g.height <= max_hops
                      and (g["ts"].max() - g["ts"].min()) <= window_s)
        rows.append((aid, g.height, detectable, bool(g["flag"].all()), bool(g["flag"].any())))
    return pl.DataFrame(rows, orient="row",
                        schema=["attempt_id", "hops", "detectable", "found_whole", "found_any"])


def evaluate(tx, flagged, max_hops, window_s):
    """Precision of ring flags, and recall on labeled CYCLE attempts, both raw
    and against the detectable ceiling."""
    df = tx.with_columns(pl.col("tx_id").is_in(list(flagged)).alias("flag"))
    att = cycle_attempts(df, max_hops, window_s)
    det = att.filter(pl.col("detectable"))
    n_flag = int(df["flag"].sum())
    tp = int(df.filter(pl.col("flag") & (pl.col("is_laundering") == 1)).height)
    cyc = df.filter(pl.col("pattern") == "CYCLE")
    cyc_hit = int(cyc["flag"].sum())
    by_pattern = (df.filter(pl.col("flag") & (pl.col("is_laundering") == 1))
                  .group_by("pattern").agg(pl.len()).sort("len", descending=True))
    return {
        "flagged_tx": n_flag,
        "precision_any_laundering": round(tp / n_flag, 4) if n_flag else None,
        "cycle_tx_total": cyc.height,
        "cycle_tx_found": cyc_hit,
        "recall_on_cycle_pattern": round(cyc_hit / cyc.height, 4) if cyc.height else None,
        "flagged_laundering_by_pattern": {str(k): v for k, v in by_pattern.iter_rows()},
        "cycle_attempts": att.height,
        "cycle_attempts_detectable": det.height,
        "detectable_ceiling": round(det.height / att.height, 4) if att.height else None,
        "attempts_found_whole": int(att["found_whole"].sum()),
        "recall_whole_vs_all_attempts": round(att["found_whole"].mean(), 4) if att.height else None,
        "recall_whole_vs_detectable": round(det["found_whole"].mean(), 4) if det.height else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"],
                   help="all = review the whole period, so cycles that cross split boundaries stay whole")
    p.add_argument("--window-days", type=float, default=config.CYCLE_WINDOW_DAYS)
    p.add_argument("--max-hops", type=int, default=config.CYCLE_MAX_HOPS)
    p.add_argument("--no-amount-filter", action="store_true",
                   help="structure only, to show how many coincidental loops the amount rule removes")
    args = p.parse_args()

    tx = pl.read_parquet(config.PROCESSED / "transactions.parquet")
    if args.split != "all":
        tx = tx.filter(pl.col("split") == args.split)
    tx = tx.with_columns(pl.col("timestamp").dt.epoch("s").alias("ts"))

    t0 = time.time()
    tol = None if args.no_amount_filter else config.CYCLE_HOP_RATIO
    rings = find_rings(tx, int(args.window_days * 86400), args.max_hops, config.CYCLE_MAX_BRANCH, tol)
    elapsed = time.time() - t0

    rows = [(eid, rid) for rid, r in enumerate(rings) for eid in r]
    ring_df = pl.DataFrame(rows, schema=[("tx_id", pl.UInt32), ("ring_id", pl.Int64)], orient="row")
    tag = "structure_only" if tol is None else "with_amount"
    ring_df.write_parquet(config.PROCESSED / f"rings_{args.split}_{tag}.parquet")

    flagged = set(ring_df["tx_id"].to_list())
    metrics = evaluate(tx, flagged, args.max_hops, int(args.window_days * 86400))
    metrics.update({"split": args.split, "amount_filter": tol, "rings_found": len(rings), "seconds": round(elapsed, 1),
                    "window_days": args.window_days, "max_hops": args.max_hops,
                    "ring_length_counts": dict(sorted(
                        {str(k): v for k, v in pl.Series([len(r) for r in rings] or [0])
                         .value_counts().iter_rows()}.items()))})
    (config.RESULTS / f"rings_{args.split}_{tag}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()