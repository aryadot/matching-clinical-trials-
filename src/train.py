"""Step 5: train two XGBoost models and compare them.

  table        - table features only (the baseline)
  table_graph  - table features plus graph features

Both train on the training period, stop early on the validation period, and
score the test period. Everything else is identical, so the difference in
results is what the graph features add.

Output: data/processed/test_scores.parquet and results/feature_importance_*.csv

Usage:
    python -m src.train
"""

import polars as pl
import xgboost as xgb

from src import config
from src.features import GRAPH_FEATURES, TABLE_FEATURES

MODELS = {
    "table": TABLE_FEATURES,
    "table_graph": TABLE_FEATURES + GRAPH_FEATURES,
}


def fit(df, cols):
    tr = df.filter(pl.col("split") == "train")
    va = df.filter(pl.col("split") == "val")
    y_tr = tr["is_laundering"].to_numpy()

    # Laundering is rare, so positives are weighted up by the class ratio.
    pos = max(int(y_tr.sum()), 1)
    model = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=(len(y_tr) - pos) / pos,
        eval_metric="aucpr", early_stopping_rounds=50, tree_method="hist", n_jobs=-1,
    )
    model.fit(tr.select(cols).to_numpy().astype("float32"), y_tr,
              eval_set=[(va.select(cols).to_numpy().astype("float32"), va["is_laundering"].to_numpy())],
              verbose=100)
    return model


def main():
    df = pl.read_parquet(config.PROCESSED / "features.parquet")
    test = df.filter(pl.col("split") == "test").select(
        "tx_id", "timestamp", "src", "dst", "amount_paid", "is_laundering", "pattern", "attempt_id")

    for name, cols in MODELS.items():
        print(f"\ntraining {name} ({len(cols)} features)")
        model = fit(df, cols)
        x_test = df.filter(pl.col("split") == "test").select(cols).to_numpy().astype("float32")
        test = test.with_columns(pl.Series(f"score_{name}", model.predict_proba(x_test)[:, 1]))
        imp = pl.DataFrame({"feature": cols, "gain": model.feature_importances_}).sort("gain", descending=True)
        imp.write_csv(config.RESULTS / f"feature_importance_{name}.csv")
        print(imp.head(10))

    test.write_parquet(config.PROCESSED / "test_scores.parquet")
    print(f"\nsaved test scores for {test.height:,} transactions")


if __name__ == "__main__":
    main()
