"""Paths and tunable settings for the whole project, in one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# IBM AML files from Kaggle (ealtman2019/ibm-transactions-for-anti-money-laundering-aml).
# HI-Small is the smallest file with a higher laundering rate; start there.
TRANS_FILE = RAW / "HI-Small_Trans.csv"
PATTERNS_FILE = RAW / "HI-Small_Patterns.txt"

# Time split by share of the timeline. Training only on the past and testing on
# the future mirrors how a detector is used, and avoids leaking future activity.
TRAIN_FRAC = 0.6
VAL_FRAC = 0.2

# Rolling windows for behavior features.
VELOCITY_WINDOW = "1d"
GRAPH_WINDOW = "7d"
PASS_THROUGH_WINDOW = "3d"

# Ring (cycle) detection: money must return to its origin, each hop later than
# the last, within this window and hop limit.
CYCLE_WINDOW_DAYS = 10
CYCLE_MAX_HOPS = 12      # labeled cycles reach 10 hops
CYCLE_MAX_BRANCH = 50   # cap neighbors explored per step so search stays tractable
# Each hop's dollar amount divided by the previous hop's must fall in this
# range. Set from src.check_amounts: p1 to p99 of training period cycles
# measured in US dollars.
CYCLE_HOP_RATIO = (0.85, 1.25)

# Investigator capacity: how many alerts a team can review per day.
ALERTS_PER_DAY = 50

# Relative costs used to pick the alert threshold.
COST_REVIEW = 1.0        # cost of reviewing one alert (an investigator's time)
COST_MISSED = 50.0       # cost of letting one laundering transaction through

for d in (RAW, PROCESSED, RESULTS):
    d.mkdir(parents=True, exist_ok=True)