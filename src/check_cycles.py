"""Diagnostic: why does the ring detector miss most labeled CYCLE attempts?

For each labeled CYCLE attempt this checks:
  - time_ordered_chain: sorted by time, does each payment start where the
    previous one ended? The ring detector requires this.
  - closes_loop: does the last payment return to the first sender?
  - span_hours: time from first to last payment; the detector's window is
    CYCLE_WINDOW_DAYS.
  - n_splits: how many of train/val/test the attempt touches. Rings are
    searched within one split, so an attempt crossing a boundary cannot be
    found whole.

Usage:
    python -m src.check_cycles
"""

import polars as pl

from src import config


def main():
    tx = pl.read_parquet(config.PROCESSED / "transactions.parquet")
    cyc = tx.filter(pl.col("pattern") == "CYCLE")

    rows = []
    for (aid,), g in cyc.group_by(["attempt_id"]):
        g = g.sort("timestamp")
        src, dst = g["src"].to_list(), g["dst"].to_list()
        chained = all(dst[i] == src[i + 1] for i in range(len(src) - 1))
        closes = dst[-1] == src[0]
        span_h = (g["timestamp"].max() - g["timestamp"].min()).total_seconds() / 3600
        # Same timestamp on several hops makes the time order ambiguous.
        ties = g.height - g["timestamp"].n_unique()
        rows.append((aid, g.height, chained, closes, round(span_h, 1), ties,
                     g["split"].n_unique(), ",".join(sorted(set(g["split"].to_list())))))

    r = pl.DataFrame(rows, orient="row", schema=[
        "attempt", "hops", "time_ordered_chain", "closes_loop", "span_hours",
        "same_time_hops", "n_splits", "splits"]).sort("attempt")

    pl.Config.set_tbl_rows(20)
    print(r.head(20))
    print(f"\nCYCLE attempts: {r.height}")
    print(f"time ordered chain:       {r['time_ordered_chain'].mean():.2%}")
    print(f"closes the loop:          {r['closes_loop'].mean():.2%}")
    print(f"has same time hops:       {(r['same_time_hops'] > 0).mean():.2%}")
    print(f"crosses a split boundary: {(r['n_splits'] > 1).mean():.2%}")
    print(f"span hours: median {r['span_hours'].median()}, max {r['span_hours'].max()}")
    print(f"longer than detector window ({config.CYCLE_WINDOW_DAYS} days): "
          f"{(r['span_hours'] > config.CYCLE_WINDOW_DAYS * 24).mean():.2%}")
    print("\nattempts by split combination:")
    print(r.group_by("splits").agg(pl.len()).sort("len", descending=True))


if __name__ == "__main__":
    main()