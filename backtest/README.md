# Costed backtest of strategies A–D (Mia)

This folder backtests the pipeline's signals for all eight pairs, without changing any pipeline code:

- three equity/ETF pairs (`results/real_2026-11-23/`);
- five futures pairs (`results/futures_2026-11-23/`, built by `prepare_futures.py`).

This README covers the single split (train 2016–2022, validation 2023–2024, test 2025–2026). The walk-forward version, refit every year on the previous five years, is in `WALK_FORWARD.md`.

## Run (repository root, Python with pandas and matplotlib)

```
python3 -m backtest.run_backtest      # backtest_summary.csv, daily ledgers, trade lists
python3 -m backtest.plot_results      # equity_<pair>.png, test_summary_table.csv
```

## Rules (fixed before looking at results)

| Item | Rule |
|---|---|
| Execution | Signal at close *t*, fill at the open of session *t*+1 |
| Prices | Raw native share prices from `data/<pair>.csv`; splits by share count; cash dividends on the ex-date |
| Position | Weight × one full unit; full unit = gross notional equal to capital ($1m per pair); B shares = −hedge_ratio × A shares; whole shares |
| Costs | $0.005/share (min $1 per order), 2 bp slippage, 0.5%/yr short borrow; no interest on cash |
| Periods | Validation 2023-01-03 → 2024-12-31; test 2025-01-02 → 2026-11-23; start flat in 2023, positions carry across the boundary |
| Controls | A and B directions × the validation-matched constants in `strategy_summary.csv` (frozen for the test) |

## Test-period results (2025-01-02 → 2026-11-23)

| Pair | Strategy | Net return | Sharpe | Max DD | Trades | Win rate | Avg exposure |
|---|---|---:|---:|---:|---:|---:|---:|
| KO/PEP | A Z-score | +2.68% | 0.19 | −11.1% | 20 | 65% | 52.4% |
| | B + AR(1) | −0.40% | −0.03 | −8.3% | 15 | 60% | 40.1% |
| | C + HMM | +0.45% | 1.09 | −0.04% | 1 | 100% | 0.5% |
| | D + AR + HMM | +0.45% | 1.09 | −0.04% | 1 | 100% | 0.5% |
| | C-control | +0.30% | 0.19 | −1.3% | 20 | 65% | 5.9% |
| XOM/CVX | A Z-score | +5.16% | 0.44 | −7.3% | 19 | 68% | 43.8% |
| | B + AR(1) | +0.66% | 0.06 | −7.5% | 11 | 55% | 30.7% |
| | C + HMM | +0.42% | 1.11 | −0.02% | 2 | 50% | 0.3% |
| | D + AR + HMM | −0.00% | −0.14 | −0.00% | 1 | 0% | 0.0% |
| | C-control | +0.12% | 0.42 | −0.2% | 19 | 63% | 1.1% |
| GLD/IAU | A Z-score | −1.13% | −2.32 | −1.1% | 22 | 0% | 24.0% |
| | B + AR(1) | −0.74% | −1.68 | −0.7% | 15 | 0% | 15.8% |
| | C + HMM | −0.95% | −3.37 | −1.0% | 19 | 0% | 11.0% |
| | D + AR + HMM | −0.65% | −2.50 | −0.7% | 12 | 0% | 7.2% |

All metrics, including validation, full period, costs, turnover and average P&L per trade, are in `output/backtest_summary.csv`.

## Findings

1. **AR(1) confirmation does not help.** B earned less than A on KO/PEP and XOM/CVX in the test, and in the full period. It mainly removes trades, including winning ones.
2. **HMM sizing mostly switches the strategy off.** In the test, C and D were invested on about 2% of days, with average exposure below 0.5% for KO/PEP and XOM/CVX. The HMM put most test days in the high-volatility state.
3. **Against exposure-matched controls, the HMM looks better, but the evidence is thin.** C beat its control on KO/PEP and XOM/CVX in both validation and test. But the test result rests on 1–2 trades and under 0.5% of capital. The control constants were matched on validation, and the HMM cut exposure further in the test, so the test exposures differ (0.5% vs 5.9% for KO/PEP).
4. **GLD/IAU loses money in every version.** Gross P&L is about zero and every trade loses after costs. The spread is too small to trade.
5. **The baseline itself is not robust.** A lost money in validation (−4.9% and −5.0%) and made money in the test (+2.7% and +5.2%), with drawdowns up to −11%.

**Answer to the main question:** on these three pairs, adding AR(1) does not improve profitability. HMM sizing improves risk-adjusted numbers mainly by cutting exposure. There is a hint of better timing than the matched controls, but too few trades to rely on.

## Futures pairs

`prepare_futures.py` builds the signals from the Databento files already in the repo, so no new data is bought. It stitches the three local chunks per root and then calls the repository's own `prepare()` and `run_pipeline()` unchanged, with training ending 2022-12-31. These cleaning steps happen before the data reaches the repository code:

- liquid listed months only (GC GJMQVZ, SI HKNUZ, ZW HKNUZ, ZS FHKNQUX, CL/HO all months);
- UTC weekend bars dropped;
- expiry restatements of the same contract (e.g. GCX1, one hour) set to the latest value, and printed;
- numeric instrument IDs that the exchange recycled for a different contract years later are split into separate contracts (the ID gets a two-digit suffix), and each bar goes to the contract live on that date. Every case is printed.

`run_futures_backtest.py` holds actual contract IDs and fills at the next session's close, because Databento's daily close is only known after the UTC day ends. Capital is $10m per pair. Costs are $2.50 per contract per side plus 1 tick.

```
python3 -m backtest.prepare_futures            # all five pairs (CL_HO and HO_HO2 need `git lfs pull` first)
python3 -m backtest.run_futures_backtest
python3 -m backtest.plot_results backtest/output_futures
```

### Futures test-period results (2025-01-02 → 2026-11-23)

| Pair | Strategy | Net return | Sharpe | Max DD | Trades | Win rate | Avg exposure |
|---|---|---:|---:|---:|---:|---:|---:|
| GC/GC2 | A Z-score | −0.49% | −0.99 | −0.6% | 22 | 36% | 19.1% |
| | B + AR(1) | −0.42% | −0.89 | −0.6% | 17 | 35% | 16.6% |
| | C, D (HMM) | no trades: HMM ranking unavailable | | | | | |
| GC/SI | A Z-score | −7.06% | −0.26 | −24.1% | 20 | 65% | 39.5% |
| | B + AR(1) | +4.37% | 0.18 | −11.0% | 16 | 63% | 28.3% |
| | C + HMM | +0.74% | 1.25 | −0.03% | 3 | 100% | 0.5% |
| | D + AR + HMM | +0.74% | 1.25 | −0.03% | 3 | 100% | 0.5% |
| | C-control | −4.06% | −0.35 | −10.9% | 20 | 65% | 17.2% |
| ZW/ZS | A Z-score | +15.59% | 1.41 | −3.2% | 23 | 74% | 28.8% |
| | B + AR(1) | +3.88% | 0.47 | −3.1% | 12 | 67% | 16.0% |
| | C, D (HMM) | no trades: HMM ranking unavailable | | | | | |
| CL/HO | A Z-score | −30.35% | −1.13 | −31.1% | 24 | 42% | 28.9% |
| | B + AR(1) | +1.05% | 0.19 | −2.4% | 6 | 33% | 5.2% |
| | C + HMM | −1.15% | −0.37 | −2.8% | 7 | 43% | 4.2% |
| | D + AR + HMM | −0.93% | −0.77 | −1.2% | 1 | 0% | 0.7% |
| | C-control | −7.87% | −1.13 | −8.1% | 24 | 42% | 7.5% |
| HO/HO2 | A Z-score | −4.29% | −0.58 | −6.0% | 22 | 55% | 38.2% |
| | B + AR(1) | −2.14% | −0.31 | −4.8% | 16 | 56% | 26.5% |
| | C + HMM | −0.56% | −1.04 | −0.8% | 6 | 33% | 5.0% |
| | D + AR + HMM | −0.45% | −1.20 | −0.5% | 2 | 0% | 1.1% |
| | C-control | −1.48% | −0.59 | −2.1% | 22 | 55% | 13.1% |

CL/HO and HO/HO2 were run on Mia's Mac, because they need the Git LFS file. In that same run, GC/GC2, GC/SI and ZW/ZS match the sandbox numbers exactly. The full table for all eight pairs is in `all_pairs_summary.csv`.

## Overall answer (all eight pairs)

**1. AR(1) confirmation does not add edge.** It lowered Sharpe in all three pairs where the baseline made money in the test: KO/PEP 0.19 → −0.03, XOM/CVX 0.44 → 0.06, ZW/ZS 1.41 → 0.47. It only "helped" where the baseline lost money, by trading less. In validation, B beat A in 4 of 8 pairs. AR filters out winners and losers alike.

**2. HMM sizing mostly reduces exposure.** In the test, exposure was often below 1%. The fair test compares Sharpe ratios with the exposure-matched control, because Sharpe does not depend on position size. On that test, C or D beat its control in **13 of 24** pair/period comparisons, close to a coin flip (`hmm_vs_controls.csv`):

- It beat the control in both periods only on KO/PEP and XOM/CVX, where the test rests on 1–2 trades.
- It avoided one clear loss on GC/SI, the silver shock of Dec 2025 to Jan 2026.
- It was worse than the control on GLD/IAU in both periods and on HO/HO2 in the test.
- On CL/HO it was better in the test but worse in validation.

**3. The baseline works on only one pair.** ZW/ZS is the only pair that made money in both validation (+10.3%) and test (+15.6%). CL/HO lost 30% in the test. Three long-spread trades (long CL, short HO) in January, February–March and July 2026 lost $3.4m between them, more than the whole test loss, as heating oil rose faster than crude. This is the fixed 1:1 hedge risk found in the previous project.

**4. The walk-forward test confirms points 1 and 2.** The model was refit every year on the previous five years and tested on 2021–2026, giving 48 pair-years. AR(1) beat the baseline in 50% of pair-years. HMM sizing beat its exposure-matched control in only 33%. Neither passed the pre-registered rule. Over 2021–2026, the ZW/ZS baseline was profitable in only 3 of 6 years. See `WALK_FORWARD.md`.

## Limitations

- CL/HO 2016–2022 needs `git lfs pull` (252 MB definition file). 162 CL bars dated before their contract's first definition were dropped (one far-dated contract, early 2016).
- Fixed capital per pair ($1m equities, $10m futures), no compounding, no margin or financing model.
- Equities fill at the open with 2 bp slippage; futures fill at the next close with 1 tick. No liquidity limit beyond whole shares or contracts.
- Few trades per pair (about 20 in each period), so single trades move the results.

