"""Diagnostic: how do amounts change along labeled CYCLE attempts?

The ring detector's amount rule compared every hop with the first hop, which
cut long cycles whose amounts shrink a little at every hop. Amounts are
compared in US dollars (amount_usd), since cycles can switch currency between
hops. This measures two ratios on labeled cycles from the training period
only, so the rule is set without looking at the test period:

  ratio_to_prev  - each hop's amount / the previous hop's amount
  ratio_to_first - each hop's amount / the first hop's amount

Usage:
    python -m src.check_amounts
"""

import polars as pl

from src import config


def main():
    tx = pl.read_parquet(config.PROCESSED / "transactions.parquet")
    cyc = (tx.filter((pl.col("pattern") == "CYCLE") & (pl.col("split") == "train"))
           .sort("attempt_id", "timestamp")
           .with_columns(
               (pl.col("amount_usd") / pl.col("amount_usd").shift(1).over("attempt_id")).alias("ratio_to_prev"),
               (pl.col("amount_usd") / pl.col("amount_usd").first().over("attempt_id")).alias("ratio_to_first"),
               pl.int_range(pl.len()).over("attempt_id").alias("hop"),
           ))

    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    for col in ("ratio_to_prev", "ratio_to_first"):
        s = cyc[col].drop_nulls()
        print(f"\n{col} (n={s.len()}):")
        print("  " + "  ".join(f"p{int(q * 100)}={s.quantile(q):.3f}" for q in qs))
        print(f"  min={s.min():.3f}  max={s.max():.3f}")

    print("\nratio_to_first by hop number (median, min):")
    print(cyc.group_by("hop").agg(pl.len(), pl.col("ratio_to_first").median().alias("median"),
                                  pl.col("ratio_to_first").min().alias("min")).sort("hop"))


if __name__ == "__main__":
    main()