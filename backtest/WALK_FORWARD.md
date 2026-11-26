# Walk-forward (sliding-window) backtest of strategies A–D

## 1. Pre-registered rules

These rules were written down before any walk-forward result was computed, and they were not changed afterwards.

**Windows.** The training window is a sliding five calendar years. The model is refit once a year and tested on the following calendar year:

| Fold | Training | Test |
|---|---|---|
| 1 | 2016-01-01 → 2020-12-31 | 2021 |
| 2 | 2017-01-01 → 2021-12-31 | 2022 |
| 3 | 2018-01-01 → 2022-12-31 | 2023 |
| 4 | 2019-01-01 → 2023-12-31 | 2024 |
| 5 | 2020-01-01 → 2024-12-31 | 2025 |
| 6 | 2021-01-01 → 2025-12-31 | 2026 (to 2026-11-23) |

**Data given to the model.** For each fold, the input price file is cut at both ends: it starts at the first day of training and ends at the last day of the test year. The repository's `run_pipeline()` is then called unchanged, with `train_end` set to the last training day. Removing rows after the test year means no future data can reach the model, even by accident.

**No embargo gap.** All model features (z-score, AR forecast, volatility, HMM filter) use past closes only. Orders decided at close *t* fill at the next session. No label is computed from future prices, so the test year can start the session after training ends.

**Pairs and parameters.** All eight pairs are run. Every setting stays as in `config/pairs.yaml`: entry |z| 2.0, exit |z| 0.25, 20-session windows, HMM weights 1.0/0.5/0.0. Nothing is tuned inside or across folds.

**Execution and costs.** These are the same as the single-split backtest (`README.md`):

| | Capital | Fill | Costs |
|---|---|---|---|
| Equities | $1m per pair | next open | $0.005/share (min $1), 2 bp slippage, 0.5%/yr borrow |
| Futures | $10m per pair | next close | $2.50/contract per side plus 1 tick, actual contract IDs |

**Year-end flattening.** Every position is closed on the last session of each test year, and the next fold starts flat. Each year is then traded by one model only. Without this, a hedge ratio estimated by last year's model would be carried into this year.

**Exposure-matched controls.** For each pair-year:

- *C-control* is the z-score direction times k, where k = Σ|target_weight_hmm| / Σ|signal_baseline| over the same test year.
- *D-control* is the AR-confirmed direction times Σ|target_weight_combined| / Σ|signal_ar|.

The controls are measuring instruments, not tradable strategies. Matching on the same year makes the requested exposure equal, so any difference comes from timing. The single-split backtest froze k from validation, and the test exposures then drifted apart (0.5% vs 5.9% on KO/PEP).

**Questions and decision rule.** Each comparison uses the pair-years where both strategies traded:

| Question | Comparison |
|---|---|
| Does AR(1) confirmation help? | Sharpe of B − Sharpe of A |
| Does HMM sizing help beyond exposure? | Sharpe of C − Sharpe of C-control |
| Does AR + HMM help beyond exposure? | Sharpe of D − Sharpe of D-control |

A component is called **useful** only if both of these hold:

- it wins in more than 60% of pair-years;
- the mean Sharpe difference is positive with a one-sample t-test p-value below 0.05.

A sign test is also reported. Pair-years are not fully independent (pairs share markets and years), so the p-values are approximate.

## 2. How to run

From the repository root. The futures inputs come from `python3 -m backtest.prepare_futures`, and CL/HO needs `git lfs pull` first.

```
python3 -m backtest.walk_forward              # all eight pairs, 6 folds each, then the summary
python3 -m backtest.walk_forward --summarize  # summary and figures from saved results only
```

All outputs go to `backtest/output_walkforward/`:

| File | Content |
|---|---|
| `yearly_all_pairs.csv` | Every pair × year × strategy: return, Sharpe, drawdown, trades, win rate, costs, turnover, exposure, control scale, HMM ranking status |
| `pooled_tests.csv` | The three pre-registered tests |
| `totals_2021_2026.csv` | Each pair and strategy over the whole 2021–2026 path |
| `folds_all_pairs.csv` | Training and test dates, hedge ratio and HMM ranking status per fold |
| `equity_<pair>.png` | Stitched equity curves with yearly refit lines |
| `pairs/<pair>/` | Daily ledgers and trade lists |
| `signals/<pair>/<year>/` | The pipeline's signals and metadata for every fold |

The run was made on Mia's Mac for all eight pairs. A separate sandbox run of the six pairs that do not need the LFS file gave identical results: 216 overlapping pair-year-strategy rows, with the largest return difference 3e-16 and identical trade counts.

## 3. Results

### Pre-registered tests (48 pair-years)

| Question | Pair-years compared | Wins | Win share | Mean Sharpe diff | Median | t-test p | Sign test p | Useful? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| AR(1): B vs A | 48 | 24 | 50% | +0.13 | +0.02 | 0.031 | 0.56 | **No** |
| HMM: C vs control | 39 | 13 | 33% | −0.18 | −0.09 | 0.92 | 0.99 | **No** |
| AR + HMM: D vs control | 37 | 15 | 41% | −0.02 | −0.07 | 0.55 | 0.91 | **No** |

Pair-years where one side never traded are excluded. These are mostly years in which the HMM could not rank its states, so its size was zero.

- **AR(1)** wins exactly half of the pair-years. The positive mean comes from a few large differences, mostly in years when the baseline lost heavily; the median is close to zero. It fails the 60% rule.
- **HMM sizing** is worse than an equally sized z-score strategy in two thirds of pair-years. Once exposure is held equal, the HMM's timing hurts rather than helps.
- **AR + HMM** is also below its control in most pair-years.

### Whole period 2021–2026, net of costs

| Pair | A z-score | B + AR | C + HMM | D + AR + HMM | Profitable years (A) |
|---|---:|---:|---:|---:|---:|
| ZW/ZS | **+16.9%** | +8.0% | +11.7% | +3.3% | 3 of 6 |
| GC/SI | +1.9% | +9.1% | −0.4% | +0.1% | 3 of 6 |
| GC/GC2 | −1.5% | −1.1% | −0.5% | −0.4% | 0 of 6 |
| GLD/IAU | −4.0% | −2.6% | −2.8% | −1.9% | 0 of 6 |
| XOM/CVX | −8.7% | −6.7% | −5.9% | −1.7% | 2 of 6 |
| HO/HO2 | −9.3% | −7.0% | −1.0% | −1.1% | 0 of 6 |
| KO/PEP | −12.3% | −9.5% | −3.5% | −1.8% | 1 of 6 |
| CL/HO | −31.6% | −42.0% | −14.7% | −13.7% | 2 of 6 |

Returns are on fixed capital: $1m for equities, $10m for futures.

### A-strategy return by year

| Pair | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|
| ZW/ZS | +22.5% | −19.8% | +7.6% | −4.3% | −2.4% | +13.4% |
| GC/SI | −2.3% | +0.9% | −3.3% | +2.6% | −6.4% | +10.3% |
| CL/HO | −3.5% | −5.3% | +7.6% | −1.5% | +1.7% | −30.6% |
| KO/PEP | −2.8% | −5.4% | −1.2% | −3.4% | −5.6% | +6.0% |
| XOM/CVX | −5.4% | −5.2% | +0.3% | −0.7% | −1.5% | +3.8% |
| HO/HO2 | −0.3% | −3.8% | −0.7% | −0.2% | −0.7% | −3.6% |
| GLD/IAU | −0.6% | −0.8% | −0.8% | −0.7% | −0.6% | −0.5% |
| GC/GC2 | −0.1% | −0.3% | −0.3% | −0.2% | −0.2% | −0.3% |

## 4. Conclusions

1. **Neither AR(1) nor HMM sizing passes the pre-registered test.** Refitting the model every year did not change the single-split conclusion. With 48 out-of-sample pair-years instead of eight two-year test periods, the HMM result became more negative: it won 33% of comparisons against its control, against 54% in the single split.
2. **Why the HMM hurts.** It sizes by recent volatility, so it is fully invested in calm periods, and markets are often calm just before a break. On CL/HO in 2026, both C and the control averaged 2.4% exposure. C lost 10.6% and the control lost 2.9%. Almost all of C's loss came in February–March 2026, when the HMM was sized up and the heating-oil spread broke (see `equity_CL_HO.png`).
3. **The yearly refit solved the stale-state problem but not the edge problem.** In the single split, the HMM spent most test days in its high-volatility state and hardly traded. With yearly refits it traded in most years (10–16% average exposure on several pairs), but its timing was not better than a constant scale.
4. **The ZW/ZS result is weaker than the single split suggested.** Over 2021–2026 the baseline made +16.9%, but only 3 of 6 years were profitable, with −19.8% in 2022 and a −21.8% drawdown. The single split's 2023–2026 evaluation window did not include 2022. ZW/ZS and GC/SI are the only pairs with a positive six-year total.
5. **Six of eight pairs lose money with the baseline over 2021–2026.** GLD/IAU and GC/GC2 lose every year, because their spreads are too small for the costs. CL/HO loses 31.6%, almost all in 2026, which again points to the fixed 1:1 crack hedge.

## 5. Limitations

- Pair-years share markets and calendar years, so they are not independent, and the p-values are approximate.
- Yahoo adjusted closes are revised after later dividends. This leaks a small amount of future information into the equity spread levels, as noted in the repository README.
- Strategy parameters (entry 2.0, exit 0.25, windows) are fixed, not re-optimised in each fold. This is deliberate, to avoid tuning leakage, but a tuned version could behave differently.
- 2026 covers 1 January to 23 November only.
- Execution and cost assumptions are the same as the single-split backtest: fixed capital, no margin or financing, no market impact.
