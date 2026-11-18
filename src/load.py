"""Step 1: load transactions, attach laundering pattern labels, split by time.

The transactions CSV marks each row as laundering or not. The patterns file
groups laundering rows into attempts, each with a type (FAN-OUT, CYCLE, ...).
Joining the two gives a pattern type and an attempt id per laundering row,
which is what makes recall per pattern and case level recall possible.

Output: data/processed/transactions.parquet

Usage:
    python -m src.load
"""

import polars as pl

from src import config

# The CSV header repeats "Account" twice, so columns are named here instead.
COLS = ["timestamp", "from_bank", "from_account", "to_bank", "to_account",
        "amount_received", "receiving_currency", "amount_paid", "payment_currency",
        "payment_format", "is_laundering"]


def _clean(df):
    """Parse types and build account ids. An account number is only unique
    within its bank, so the id combines both."""
    return (
        df.with_columns(
            pl.col("timestamp").str.strptime(pl.Datetime, "%Y/%m/%d %H:%M"),
            # Banks can appear zero padded in one file and not the other.
            pl.col("from_bank").cast(pl.Utf8).str.strip_chars_start("0").alias("from_bank"),
            pl.col("to_bank").cast(pl.Utf8).str.strip_chars_start("0").alias("to_bank"),
            pl.col("amount_paid").cast(pl.Float64),
            pl.col("amount_received").cast(pl.Float64),
            pl.col("is_laundering").cast(pl.Int8),
        )
        .with_columns(
            (pl.col("from_bank") + "_" + pl.col("from_account")).alias("src"),
            (pl.col("to_bank") + "_" + pl.col("to_account")).alias("dst"),
        )
    )


def load_transactions():
    df = pl.read_csv(config.TRANS_FILE, has_header=False, skip_rows=1, new_columns=COLS,
                     schema_overrides={c: pl.Utf8 for c in COLS})
    df = _clean(df).sort("timestamp")
    return df.with_row_index("tx_id")


def load_patterns():
    """Parse blocks like:
        BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 4 hops
        2022/09/01 00:06,021,800...,...
        END LAUNDERING ATTEMPT - CYCLE
    """
    rows, attempt_id, ptype = [], -1, None
    with open(config.PATTERNS_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                attempt_id += 1
                ptype = line.split(" - ", 1)[1].split(":")[0].strip()
            elif line.startswith("END LAUNDERING ATTEMPT"):
                ptype = None
            elif ptype is not None:
                rows.append(line.split(",") + [ptype, attempt_id])
    pat = pl.DataFrame(rows, schema=COLS + ["pattern", "attempt_id"], orient="row")
    pat = _clean(pat.with_columns(pl.col(c).cast(pl.Utf8) for c in COLS))
    return pat.select("timestamp", "src", "dst", "amount_paid", "pattern",
                      pl.col("attempt_id").cast(pl.Int64)).unique(
        subset=["timestamp", "src", "dst", "amount_paid"], keep="first")


def add_split(df):
    """Label each row train, val or test by time, using shares of transactions
    rather than shares of calendar time. Activity in this dataset is heavily
    front loaded, so calendar cuts leave almost nothing to test on."""
    ts = df["timestamp"].sort()
    n = len(ts)
    train_end = ts[int(n * config.TRAIN_FRAC)]
    val_end = ts[int(n * (config.TRAIN_FRAC + config.VAL_FRAC))]
    return df.with_columns(
        pl.when(pl.col("timestamp") < train_end).then(pl.lit("train"))
        .when(pl.col("timestamp") < val_end).then(pl.lit("val"))
        .otherwise(pl.lit("test")).alias("split")
    )


def add_usd_amount(tx):
    """Convert each payment to US dollars so amounts can be compared across
    currencies. Rates come from the data itself: payments sent in dollars and
    received in another currency imply that currency's units per dollar."""
    usd = "US Dollar"
    rates = (tx.filter((pl.col("payment_currency") == usd) & (pl.col("receiving_currency") != usd))
             .group_by(pl.col("receiving_currency").alias("payment_currency"))
             .agg((pl.col("amount_received") / pl.col("amount_paid")).median().alias("per_usd")))
    rates = pl.concat([rates, pl.DataFrame({"payment_currency": [usd], "per_usd": [1.0]})])
    missing = set(tx["payment_currency"].unique().to_list()) - set(rates["payment_currency"].to_list())
    if missing:
        print(f"no implied dollar rate for {sorted(missing)}; amount_usd left empty for those")
    print("\nunits per US dollar implied by the data:")
    print(rates.sort("payment_currency"))
    tx = tx.join(rates, on="payment_currency", how="left")
    return tx.with_columns((pl.col("amount_paid") / pl.col("per_usd")).alias("amount_usd")).drop("per_usd")


def main():
    pl.Config.set_tbl_rows(30)
    tx = load_transactions()
    pat = load_patterns()
    tx = tx.join(pat, on=["timestamp", "src", "dst", "amount_paid"], how="left")
    # Drop the sparse tail at the end of the period: days with under 1% of a
    # typical day's volume are mostly laundering and would inflate test metrics.
    daily = tx.group_by(pl.col("timestamp").dt.date().alias("day")).agg(pl.len())
    cutoff = daily["len"].median() * 0.01
    keep_days = daily.filter(pl.col("len") >= cutoff)["day"]
    dropped = daily.filter(pl.col("len") < cutoff).sort("day")
    print(f"dropping {dropped['len'].sum():,} transactions on {dropped.height} sparse days: "
          f"{dropped['day'].to_list()}")
    tx = tx.filter(pl.col("timestamp").dt.date().is_in(keep_days.implode()))

    tx = add_split(tx)
    tx = add_usd_amount(tx)

    out = config.PROCESSED / "transactions.parquet"
    tx.write_parquet(out)

    # Quick profile, useful for the write up's data section.
    n, n_l = tx.height, int(tx["is_laundering"].sum())
    print(f"{n:,} transactions, {n_l:,} laundering ({n_l / n:.4%})")
    print(f"accounts: {pl.concat([tx['src'], tx['dst']]).n_unique():,}")
    print(f"time range: {tx['timestamp'].min()} to {tx['timestamp'].max()}")
    print("\nby split:")
    print(tx.group_by("split").agg(pl.len(), pl.col("is_laundering").sum()).sort("split"))
    print("\nlaundering rows by pattern (unlabeled = laundering rows not in the patterns file):")
    print(tx.filter(pl.col("is_laundering") == 1)
          .group_by("pattern").agg(pl.len()).sort("len", descending=True))
    print("\nby day:")
    print(tx.group_by(pl.col("timestamp").dt.date().alias("day"))
          .agg(pl.len(), pl.col("is_laundering").sum()).sort("day"))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()