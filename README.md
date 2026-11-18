# AML Ring Detector

Money laundering rarely looks suspicious one transaction at a time. It shows up in structure: money that fans into one account and leaves again, or loops through several accounts back to where it started. This project measures how much that structure helps an investigations team, and what it costs in false alarms.

I compared a model that sees each transaction on its own with one that also sees the network around it, then looked directly at two classic laundering signals: rings (money that loops back to its origin) and mule accounts (accounts that receive money and quickly pass it on). I evaluated everything the way an investigations team works: a fixed number of alerts per day, recall for each laundering pattern, and alerts grouped into cases.

## Key results

All results are on the held-out test period.

| | Transaction features only | Plus graph features |
|---|---|---|
| PR-AUC | 0.033 | 0.171 |
| Precision at 50 alerts a day | 8.7% | 57.3% |
| Laundering cases with at least one alert | 6.6% | 27.3% |

- **Graph features made alerts useful.** At 50 alerts a day, the share that were real laundering rose from 8.7% to 57.3%.
- **Rings:** my ring search found 39 of the 40 laundering cycles that are detectable within its time and hop limits (97.5%), at 20.9% precision.
- **Mules:** a simple pass-through score ranked mule accounts at 8% precision in its top 100, against a 1% base rate.

## Data

IBM's synthetic AML transactions (Kaggle: `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`), the HI-Small version. The data comes from a simulated financial system in which laundering was planted using known patterns (fan-in, fan-out, cycles, scatter-gather and others). Because IBM generated it, every laundering transaction is labeled along with the pattern it belongs to. That is what makes recall per pattern and per case measurable, which real bank data cannot offer.

The data is synthetic, so the absolute numbers will not transfer to a real bank. Real data adds customer information, messier behavior and much noisier labels.

## What I found along the way

### 1. A calendar split left almost nothing to test on

I first split by calendar date, but transactions are heavily concentrated in the first days of the file, and the test period ended up with 123 rows. I switched to splitting by share of transactions (60/20/20 in time order) and dropped the sparse tail days at the end of the file, which held 1,108 transactions with less than 1% of the typical daily volume.

### 2. My rolling window features were silently misaligned

The first version computed rolling features and joined them back by position. A brute-force check on a sample of accounts showed the values did not match the transactions they were attached to. I rebuilt the step to join on account and timestamp instead, and the check then matched exactly. Getting this wrong would have produced features that looked reasonable but described the wrong transactions.

### 3. Graph features helped some patterns and not others

| Pattern | Transaction features only | Plus graph features |
|---|---|---|
| FAN-IN | 0% | 28.2% |
| BIPARTITE | 5.8% | 1.9% |

Fan-in, where many accounts feed one, is invisible one transaction at a time and becomes visible once the model sees an account's recent counterparties. Bipartite laundering got slightly worse, so graph features are not a uniform improvement.

### 4. Most of the transaction-only model's skill came from one field

I retrained both models without the payment format field. The transaction-only model fell to a PR-AUC of 0.003 and 0% precision at capacity, so it had been relying almost entirely on payment format. The graph model fell to 0.028 PR-AUC but kept 30.7% precision at capacity, which shows that the network structure carries real signal on its own.

### 5. Ring detection needed two fixes before it worked

Laundering cycles can only be confirmed after the loop closes, so I treated ring detection as a batch review, separate from the real-time model. My ring search follows money forward in time within a 10-day window and up to 12 hops.

- **Cycles crossed the split.** 46% of labeled cycles had transactions in more than one period, and some reached 10 hops. Searching within the test period alone cut them off, so I ran the search across the full timeline.
- **Currency changes broke the amount rule.** Launderers lose a little money at each hop, so I required each hop's amount to stay close to the previous one. Raw ratios ranged from 0.01 to 680 because money changed currency along the way. I converted every amount to US dollars, using exchange rates implied by the data itself, and compared each hop with the one before it.

| Ring search | Detectable cycles found | Transactions flagged | Precision |
|---|---|---|---|
| Original amount rule | 35% | | 15.5% |
| Structure only (no amount rule) | 95% | 9,301 | 6.0% |
| USD amounts, hop by hop | 97.5% (39 of 40) | 1,635 | 20.9% |

Only 40 of the 54 labeled cycle attempts can be found within these time and hop limits at all, so the honest ceiling is 74%, and the search reaches almost all of it. The amount rule also cut runtime from 940 to 228 seconds.

### 6. A simple mule score was more reliable than betweenness

Betweenness centrality is a common way to find accounts that sit between others, but it also flags payment processors, payroll accounts and large merchants. On this data it was also unstable: across sampling runs, its precision in the top 100 moved between 0% and 8%, and its high-volume false alarms between 9 and 60. A simple pass-through score (money in, then most of it out again within a short time) reached 8% precision in its top 100 against a 1% base rate, with 26 high-volume false alarms.

### 7. Alerts cluster into cases

Investigators work cases, not single alerts. I grouped alerts that share accounts into cases using connected components. The graph model's alerts cluster more tightly (150 alerts formed 104 cases, against 135 for the transaction-only model), and it covers far more of the laundering attempts: 27.3% of cases receive at least one alert, against 6.6%.

## Limitations

- **Synthetic data.** The patterns are cleaner than real laundering, and real launderers adapt to whatever is being monitored.
- **No customer information.** Real monitoring uses account age, customer type and declared business, which this data does not include.
- **Ring search is bounded.** Cycles longer than 12 hops or slower than 10 days are out of reach by design.
- **Betweenness is sampled.** Exact betweenness would be more stable but is too slow on the full graph.

## Method

- **Split:** 60/20/20 by share of transactions, in time order. Every rolling window looks backward only, and PageRank uses the training period only, so no feature uses information from the future.
- **Features:** transaction fields (amount, currency, payment format), rolling counts and sums per account over 1, 3 and 7 days, new counterparties in each window, PageRank, and a pass-through score.
- **Model:** XGBoost with class weighting and early stopping on PR-AUC.
- **Evaluation:** PR-AUC, precision at 50 alerts per day, recall per laundering pattern, a cost-based threshold, and case-level recall after grouping alerts into connected components.

## How to run

Place `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` in `data/raw/`.

```
pip install -r requirements.txt

python -m src.load                                  # parse, label patterns, convert to USD, split
python -m src.features                              # transaction and graph features
python -m src.train                                 # both models
python -m src.evaluate                              # capacity, patterns, cost threshold, cases
python -m src.ablation                              # both models without payment format
python -m src.check_cycles                          # how labeled cycles span the split and hops
python -m src.check_amounts                         # hop-to-hop amount ratios in USD
python -m src.rings --split all                     # ring search with the amount rule
python -m src.rings --split all --no-amount-filter  # structure only, for comparison
python -m src.mules --split test                    # pass-through score vs betweenness
```

Ring search and sampled betweenness are the slowest steps. If they take too long, lower `CYCLE_MAX_HOPS` in `src/config.py` or `--k-sample` for mules.

## Repository structure

```
src/
  config.py          split, window, ring and alert settings
  load.py            parsing, pattern labels, USD conversion, split
  features.py        transaction, rolling window and graph features
  train.py           XGBoost models
  evaluate.py        capacity, pattern recall, cost threshold, cases
  ablation.py        models without payment format
  check_cycles.py    diagnostics on labeled cycles
  check_amounts.py   diagnostics on hop amount ratios
  rings.py           time-ordered ring search
  mules.py           pass-through score vs betweenness
results/             outputs written by the scripts
```