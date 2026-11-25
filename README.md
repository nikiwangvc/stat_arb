# stat_arb

Generate end-of-session pair-spread targets and contract-level prices for a separate backtester. The project has three equity/ETF pairs and five commodity-futures pairs. GC/GC2 models the first and second eligible gold expiries under the configured roll rule.

## Real-data evaluation through November 23, 2026

**KO/PEP is the first candidate for a costed out-of-sample test.** It had the strongest training evidence of mean reversion. All four strategies still await performance evaluation in the teammate’s backtester. The [strategy summary](results/real_2026-11-23/strategy_summary.csv) covers all 32 pair/strategy combinations. Empty performance cells mean unevaluated.

Each equity/ETF pair covers 2,739 matched NYSE sessions. The November 24 run added only the November 23 session for each of the six symbols. The hedge, AR(1), scaler, HMM and volatility rankings were fitted on January 4, 2016 through December 30, 2022 (1,762 closes). The validation period was January 3, 2023 through December 31, 2024 (502 closes). The reserved test period was January 2, 2025 through November 23, 2026 (475 closes). Targets carry forward across the validation/test boundary. The shortlist uses training evidence only.

| Pair and diagnostic chart | Training price correlation | Engle–Granger p | Spread ADF p | AR(1) slope | Half-life in sessions | Training volatility states |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [KO/PEP](results/real_2026-11-23/KO_PEP/diagnostics.png) | 0.9700 | 0.0219 | 0.0051 | 0.9851 | 46.1 | All three separated |
| [XOM/CVX](results/real_2026-11-23/XOM_CVX/diagnostics.png) | 0.8385 | 0.7676 | 0.5419 | 0.9976 | 286.5 | All three separated |
| [GLD/IAU](results/real_2026-11-23/GLD_IAU/diagnostics.png) | 0.99996 | 0.7707 | 0.5485 | 0.8785 | 5.4 | High separated, low/medium provisional |

The spread is the first leg’s adjusted price index minus the training-fitted slope times the second leg’s index. The Engle–Granger test accounts for estimating that hedge. A small p-value supports a stable long-run relationship. KO/PEP passes a 5% individual screen, though its p-value exceeds 0.0167 after a simple correction for screening three pairs. XOM/CVX’s mean spread shifted from 34.3 to 12.9 between training halves. GLD/IAU’s fitted half-life describes a 5.4-session decay under the AR model, while its cointegration test gives little support for a stable equilibrium. Those two pairs are lower-priority candidates.

All three HMMs reached the configured tolerance. The low, medium and high states for KO/PEP and XOM/CVX each had at least 27% average filtered training probability and at least 95% probability of persisting one more session. GLD/IAU’s low and medium states had mean trailing volatilities of 0.0727 and 0.0752 spread-index points, well short of the required 25% increase. Only its high state was persistent (98.3%). None of the pairs met the model’s criteria for identifying both favorable and trending states. From training to validation, the average daily probability of high volatility rose from 32% to 63% for KO/PEP and from 28% to 96% for XOM/CVX. This helps explain the small position sizes below. [State occupancy, volatility and persistence](results/real_2026-11-23/hmm_states.csv)

**Performance and exposure controls.** The repository exports targets and prices. Net returns, Sharpe ratios, drawdowns, trades, turnover, realized exposure and the incremental value of AR or HMM remain unknown. Sizing uses the original low/medium/high weights of 1.0/0.5/0.0. To control for smaller positions, multiply each unweighted direction by the constant below. Each constant equals the sum of absolute HMM-sized targets divided by the sum of absolute control directions during validation. Freeze these constants for the test.

| Pair | Z-score control for HMM | AR-confirmed control for AR + HMM |
| --- | ---: | ---: |
| KO/PEP | 0.1132 | 0.1251 |
| XOM/CVX | 0.0247 | 0.00125 |
| GLD/IAU | 0.7806 | 0.8061 |

These controls match average requested size in validation. Verify realized gross exposure after fills, hedging and lot rounding, particularly for the very small XOM/CVX weights. Test A–D and the controls using the same initial capital, margin, financing, short-borrow, commissions and slippage. Fill after both closes, at the next eligible session’s tradable price. Use native share prices with splits and distributions from the input CSV. Attribute P&L by fill/holding date across the split and leave the final target pending if its next fill lies outside the sample.

**Futures coverage.** GC/GC2, CL/HO, GC/SI, ZW/ZS and HO/HO2 had no real local contract data. Databento lists the underlying exchanges back to 2010. Each estimate-only invocation for January 1, 2016 through November 24, 2026 (exclusive) stopped at the missing account key. The account-specific prices and entitlements are unknown. The importer made zero billable requests. The synthetic gold fixture is excluded. Before obtaining data, quote definitions and session-aligned bars for the intended dates and obtain explicit purchase approval. Databento daily bars use UTC boundaries. Match both legs to exchange sessions before using a futures close or next-session open, and verify contract IDs, delivery months, expiry, multiplier, quote conversion and roll overlaps. [Feed coverage](https://databento.com/docs/datasets/glbx-mdp3) · [Bar timing](https://databento.com/docs/schemas/ohlcv) · [Cost estimates](https://databento.com/docs/api-historical/metadata/metadata-get-cost)

**Before IBKR paper trading**, reconcile the teammate’s positions and cash ledger on split, dividend and partial-fill examples. Verify borrow, sizing limits, margin and both legs’ broker contract IDs. Check permissions and data subscriptions in the paper account, and exercise the handling of rejected or partially filled legs there. IBKR simulates fills using the top of the book, which limits execution comparisons. [IBKR paper trading](https://www.interactivebrokers.com/en/software/paperTrader2.php)

The [coverage record](results/real_2026-11-23/coverage.csv) identifies each verified input by SHA-256. To replay the snapshot, use the pinned model environment and a fresh output directory. If a current input has advanced, use the archived input with the hash in the coverage record. The last command uses a Python with pandas and Matplotlib (3.11.2 for these figures). Plotting is optional for model fitting.

```sh
snapshot=results/real_2026-11-23
replay=$(mktemp -d results/replay.XXXXXX)
cp "$snapshot/coverage.csv" "$replay/"
for pair in KO_PEP XOM_CVX GLD_IAU; do
    .venv/bin/python -m scripts.run_pipeline --pair "$pair" --input "data/$pair.csv" \
        --train-end 2022-12-31 --output-dir "$replay/$pair"
done
python3 -m scripts.summarize_research "$replay" --validation-end 2024-12-31
```

## Run the example

From the repository root, use Python 3.9–3.12. The following example generates a deterministic **synthetic test fixture**. Its dates are weekdays and its prices, IDs and positions are for integration testing.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/make_fixture.py data/synthetic_gc.csv
python -m scripts.run_pipeline --input data/synthetic_gc.csv --pair GC_GC2 --train-end 2025-06-30
python -m pytest -q
```

The example fits through June 30 inclusive and writes 50 evaluation rows, July 1 through September 8, 2025. Its low and medium training volatility estimates have a difference interval spanning zero. The export uses their observed order for sizing and marks it provisional.

For market data, pass your local file to `--input`, supply its expiry roster in `config/pairs.yaml` and choose the training cutoff before inspecting evaluation outcomes. Use `--config` for a different YAML file and `--output-dir` for a separate run. Each successful run replaces the three export files in its output directory.

## Real equity and ETF data

With the virtual environment active, install the dependencies and run each pair from the repository root. The downloader uses the NYSE regular-session calendar, including holidays and early closes. It requests only missing session ranges per symbol from 2016 through the latest completed close. At each boundary it uses observed prices, splits and distributions to align the two adjusted-price vintages. It archives the previous input at `data/archive/<sha256>/<pair>.csv` before publishing a complete update. A fully covered pair makes no history request.

```sh
python -m pip install -r requirements.txt
run_dir=$(mktemp -d results/yahoo.XXXXXX)
for pair in XOM_CVX KO_PEP GLD_IAU; do
    python -m scripts.download_yahoo --pair "$pair" &&
        python -m scripts.run_pipeline --pair "$pair" --input "data/$pair.csv" \
        --train-end 2022-12-31 --output-dir "$run_dir/$pair"
done
python -m src.screening "$run_dir/XOM_CVX" "$run_dir/KO_PEP" "$run_dir/GLD_IAU" --output "$run_dir/pair_comparison.csv"
python -m pytest -q
```

Each pair directory in the run contains the three backtester exports. The corresponding `data/<pair>.csv` retains dividends, capital gains, split ratios, Yahoo adjusted closes and the inputs used to translate back to historical share units. Include that file when sharing the exports with the backtester.

**Price and quantity conventions.** The Yahoo download uses `auto_adjust=False` and requests corporate actions. Yahoo OHLC history uses split-adjusted share units. The importer restores prices and distributions to each session’s units using the subsequent split product, `yahoo_split_factor`, and divides volume by that factor. The model uses `research_close = 100 × adj_close / first_adj_close`. Rebasing cancels common retrospective rescaling from later corporate actions. Vendor corrections to individual observations can still change a later download. [yfinance price history API](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html)

For these inputs, `spread`, `raw_spread`, forecasts and the fitted coefficient in metadata use research-index units. The signal CSV’s `hedge_ratio` translates that coefficient into shares at the signal close. It equals the fitted slope times `(research_close_B / close_B) / (research_close_A / close_A)`. Execute targets against raw OHLC at the next tradable session, carry actual shares through splits and account for distributions from the source CSV. A split between signal and fill also changes the quantity to execute.

**Training screen.** All three candidates were specified before evaluation. The comparison uses the same 1,762 training sessions, January 4, 2016 through December 30, 2022. It records price-level correlation, the fitted slope, the Engle–Granger p-value for OLS pairs, linked-spread ADF p-value, AR coefficient, half-life and spread mean/standard deviation in each chronological half. Half-life is `−log(2) / log(phi)` in sessions for `0 < phi < 1`. Calendar and fixed-unit spreads receive the linked-spread diagnostics and a blank cointegration result. Each model metadata file contains the screen, convergence history, state occupancy, inward and continuation rates, and label decision.

## Optional Databento futures

Install the official SDK only for this workflow. Open the project-root `.env` file and paste your key immediately after `DATABENTO_API_KEY=`. Save the file. Git ignores it, and the importer reads it on each run. An exported shell value takes precedence.

```sh
python -m pip install 'databento==0.64.0'
```

The same commands work with `pair` set to any of `GC_GC2`, `CL_HO`, `GC_SI`, `ZW_ZS` or `HO_HO2`. Select dates and a training cutoff appropriate to your research. This example quotes one calendar year.

```sh
pair=GC_GC2
python -m scripts.download_databento --pair "$pair" --start 2024-01-01 --end 2025-01-01
```

The first command only obtains the account’s estimate for both GLBX.MDP3 requests, instrument definitions and daily bars. For a purchase, the following command re-estimates the outstanding requests and displays the total before prompting for the literal word `DOWNLOAD`. An unavailable or invalid estimate stops the import. Complete vendor files stay in the dated directory for reuse after an interrupted conversion.

```sh
python -m scripts.download_databento --pair "$pair" --start 2024-01-01 --end 2025-01-01 --download
input_dir="data/databento/${pair}_2024-01-01_2025-01-01"
python -m scripts.run_pipeline --pair "$pair" --input "$input_dir/prices.csv" --config "$input_dir/pairs.yaml" --train-end 2024-08-30
```

The importer queries parent roots and filters definitions to outright contracts. It joins actual instrument IDs to raw symbols and expirations, checks unit quantities, currency and native ticks, and creates a run-specific expiry roster. The prices CSV retains the numeric ID and vendor symbol. The contract key adds the expiry to disambiguate recurring year codes. Configured expiry ranks and calendar-day buffers determine the selected pair on each observed date. `rolls.csv` records both outgoing and incoming contract IDs and the first date of each change, including training rolls. Missing selected trades or prior-close overlap stop conversion. Verify the eligible month's liquidity, the feed's date coverage and first-notice rules before modeling. [Databento definitions](https://databento.com/docs/schemas/instrument-definitions) · [Databento unit conventions](https://databento.com/docs/examples/instrument-definitions/contract-notional)

Databento `ohlcv-1d` uses **UTC calendar days**. A row labeled `D` becomes available at or after 00:00 UTC on `D+1`. These bars can include parts of two exchange sessions. Schedule fills only at a tradable session after that availability time. An exchange-session-open backtest needs session-aligned execution prices. The `end` argument is exclusive. [Daily bar conventions](https://databento.com/docs/schemas/ohlcv) · [Historical cost estimates](https://databento.com/docs/api-reference-historical/metadata/metadata-get-cost)

The CL/HO configuration compares independently rolled near contracts in USD/barrel and may select different delivery months. HO/HO2 is also expressed in USD/barrel. ZW and ZS are quoted in US cents/bushel with 5,000 bushels per contract, USD 50 per cent move and a modeling factor of 0.01. Gold and silver use USD/troy oz and their own contract sizes. Recheck terms if a venue changes a tick or contract specification.

## Input CSV and contract selection

| Column | Meaning |
| --- | --- |
| `date`, `symbol`, `close` | Required. ISO trading-session date, configured source symbol and finite closing price in the native quote unit. |
| `contract_expiry` | Required for futures. Use the actual last trading date as YYYY-MM-DD. |
| `contract` | Optional stable vendor contract ID. Supply it consistently for each futures expiry. The fallback identifier is `symbol@YYYY-MM-DD`. |
| `contract_multiplier` | Optional cash P&L per one native price point per contract or share. Missing values use the leg configuration. |
| `open`, `high`, `low`, `volume` | Optional observations passed to the price export. Missing observations remain NaN. |

The following rows illustrate the format using the synthetic fixture.

```csv
date,symbol,contract_expiry,contract,close,contract_multiplier
2024-10-01,GC,2024-11-26,SYN-GC-202411,2202.57,100
2024-10-01,GC,2024-12-27,SYN-GC-202412,2203.96,100
```

- **Contract selection.** Each futures leg supplies a sorted roster of actual expiries, an expiry rank and a roll buffer in calendar days. At close `t` the pipeline selects the specified rank among expiries strictly later than `t + roll_days`. Both gold aliases use the source symbol `GC`. The example selects ranks 1 and 2 with a 35-day buffer and a multiplier of 100 USD per USD/oz move. GC2 and HO2 are local aliases. For actual data, verify the eligible roster, point-in-time listings, first-notice dates, liquidity and roll buffer against the contracts you intend to hold. [CME gold specifications](https://www.cmegroup.com/market-regulation/files/gold-futures-and-options-fact-card.pdf)
- **Alignment.** Each date observed for either source symbol must have a close for both selected legs. A roll also requires the prior observed session’s close for each incoming contract. A missing required quote or duplicate symbol/date/expiry stops the run. The CSV supplies the session calendar. A date absent from every selected source symbol is invisible, so check coverage against your exchange calendar. Match closing or settlement conventions and publication times across legs.
- **Instrument identity.** Use `kind: future` for expiry-specific prices, `equity` or `etf` for shares and `continuous` for research series. Share contract IDs equal the ticker. Continuous legs have empty contract identities serialized as `NaN`, and their targets carry `contains_continuous=True`. Use point-in-time price histories. Historical vendor adjustments can introduce future information.
- **Validation.** The loader checks finite prices, positive multipliers, unique contract identities within each symbol, post-expiry quotes and negative volume. Prices must be positive by default. A feed that permits zero or negative prices can use `allow_nonpositive: true` on that leg.

## Spreads and models

Define each leg’s source symbol, kind, native `quote_unit`, converted `model_unit`, `price_factor` and `multiplier`. Each pair selects two leg aliases and a method. With converted prices `A` and `B`, the quoted spread is `raw_spread = A − hedge_ratio × B`.

| Pair | Configuration |
| --- | --- |
| GC/GC2, HO/HO2 | Use `calendar`, the same futures chain and increasing expiry ranks. Both pairs are configured. The optional importer populates verified expiry rosters for its run. |
| CL/HO | Use `unit` and choose economically matching delivery tenors. For USD/barrel CL and USD/gallon HO, set factors 1 and 42, model units USD/barrel, multipliers 1,000 and 42,000, and hedge ratio 1. This ordering gives CL minus converted HO. A feed in cents/gallon needs factor 0.42 and cash multiplier 420. The selector ranks expiries independently for each root, so validate the selected delivery months. [CME crack spread example](https://www.cmegroup.com/articles/2024/trading-crack-spreads.html) |
| XOM/CVX, KO/PEP, GLD/IAU, GC/SI, ZW/ZS | `ols` estimates the slope of A on B with an intercept using training closes. The spread subtracts the fitted slope times B. The intercept is reported in metadata. For commodity pairs, verify configured units, multipliers and tenor conventions against your feed. |

On a roll, the new additive offset makes the incoming pair’s previous close equal to the previous linked spread. The roll-day change therefore uses the incoming contracts’ own price changes. `spread = raw_spread + roll_adjustment`. This forward adjustment preserves earlier levels. Seasonal differences between contracts can still affect the spread’s behavior.

- **Training.** The fit is frozen at `--train-end`. Only later rows receive exported forecasts and targets. The hedge fit, AR parameters, scaler, HMM parameters and state labels all use training data. The z-score uses the last 20 linked levels including today, with sample standard deviation. An incomplete or constant window yields NaN. The training ADF diagnostic describes the linked spread. For OLS pairs the Engle–Granger test uses the two converted training price series. Interpret each under its assumptions, including the effects of rolls and structural breaks.
- **AR(1).** Statsmodels AutoReg fits an intercept and one lag. At close `t`, the next forecast is `intercept + phi × spread[t]`. AR confirmation requires the forecast to be closer to today’s rolling mean than today’s level. Metadata includes residual scale, AIC, BIC and the stationary long-run mean when defined.
- **HMM.** A seeded three-state diagonal Gaussian HMM uses the daily linked spread change and the trailing 20-change sample volatility. The scaler is fit on complete training features. Filtering uses hmmlearn’s compiled log-forward routine with per-row normalization. The final training posterior initializes the evaluation filter through one transition. The pinned hmmlearn version exposes this routine through a private interface. A regression test compares every row to the terminal posterior of its own prefix. [hmmlearn implementation](https://github.com/hmmlearn/hmmlearn/blob/0.3.3/src/hmmlearn/base.py)
- **Volatility ranking.** For each state, take the mean observed trailing spread-change volatility on training closes where that state’s filtered probability is at least `state_confidence` (0.70). Sort the three means in ascending order. Require EM convergence, at least `min_state_days` (25) confident closes per state and a strict ordering. A numerical tie or insufficient evidence for an ordering produces an unavailable multiplier (NaN) and zero sized exposure.
- **Separation.** To assess each adjacent difference, regress training volatility on the three confident-state indicators. The HAC covariance retains the full chronology, with a Bartlett kernel and 19 lags for a 20-session window. The 95% family-wise interval check accounts for all three possible pairwise contrasts. Each higher mean must also exceed `volatility_ratio` (1.25) times its neighbor. A weak gap or interval spanning zero marks the ranking **provisional**. Sizing still uses the strict empirical order. Volatility also enters the HMM as a feature. The intervals condition on that fitted model and its selected training days. Longer dependence, estimation uncertainty and changes in volatility after training can affect the interpretation. [Statsmodels HAC covariance](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html)
- **Risk size.** At each evaluation close, look up the filtered probability of each training rank and compute `hmm_risk_multiplier = w_low × p_low + w_medium × p_medium + w_high × p_high`. The experimental YAML setting `hmm_risk_weights` defaults to `{low: 1.0, medium: 0.5, high: 0.0}`. Older configs use the same defaults. For probabilities of 0.60, 0.30 and 0.10, respectively, the multiplier is 0.75. Metadata records state IDs by rank, the weights, comparison intervals and the separation decision. The historical favorable, trending and unstable probabilities remain available as diagnostics.
- **Direction.** Both directional strategies start flat. A close strictly below −2 proposes a long spread and one strictly above +2 proposes a short. AR requires the forecast to move closer to today’s mean. Each position persists until the z-score reaches or crosses the near edge of the ±0.25 exit band. A roll or unavailable z-score flattens the direction. A crossing exits first, with a fresh entry possible at a later close.

## Backtester contract

Each `signals.csv` row is keyed by `(date, pair)` and uses information through that date’s closes. The four `signal_*` columns are integer directions of −1 short spread, 0 flat and +1 long spread. `signal_hmm` follows `signal_baseline` and `signal_combined` follows `signal_ar`. The raw z-score proposal is `entry_direction`, with `ar_confirms` supplying AR entry confirmation. The legacy `hmm_confirms` field reports the favorable-probability threshold for historical comparisons. The numbered HMM columns contain filtered probabilities in state-ID order.

**Use the signed target weights for fills.** `target_weight_hmm` sizes the baseline direction and `target_weight_combined` sizes the AR-confirmed direction. Multiply a strategy’s full-unit hedged position by its signed target weight **once**. For example, a combined target of −0.75 calls for 75% of the unit short spread. The `hmm_risk_multiplier` column provides the unsigned size for auditing. Both legs resize together and the hedge ratio governs their relative quantities.

A flat direction, zero multiplier or unavailable multiplier targets zero exposure. An open position can resize on each close while its direction persists. After exposure reaches zero, a fresh qualifying z-score entry is required to reopen, plus AR confirmation for combined. A rise in the risk multiplier alone cannot open a trade. Evaluate turnover, costs and lot rounding at the next eligible fill.

**Exact signals.csv header**

```csv
date,pair,leg_a,leg_b,contract_a,contract_b,contains_continuous,spread,raw_spread,roll_adjustment,roll,hedge_ratio,z_score,rolling_mean,ar_pred_next_spread,ar_pred_change,hmm_p_state_0,hmm_p_state_1,hmm_p_state_2,hmm_p_favorable,hmm_p_trending,hmm_p_unstable,entry_direction,ar_confirms,hmm_confirms,signal_baseline,signal_ar,signal_hmm,signal_combined,source_file,hmm_risk_multiplier,target_weight_hmm,target_weight_combined
```

**Exact leg_prices.csv header**

```csv
date,symbol,kind,contract,contract_expiry,close,contract_multiplier,open,high,low,volume,source_file
```

The prices file contains all supplied quotes for the selected roots, including inactive expiries and training history. Resolve `leg_a` and `leg_b` to their source symbols via metadata, then join each tradable leg on `(date, symbol, contract)`. Price actual held contracts through the roll. For one long A contract, signed B quantity is `−hedge_ratio × (price_factor_B / price_factor_A) × (multiplier_A / multiplier_B)`. Position sizing, lot rounding and closing outgoing IDs belong to the backtester.

**Execution starts at the next tradable session after both closes are known.** Use that session’s open if supplied and executable, or a later observed price under an explicit fill convention. A next-close fill starts earning P&L after that fill. A flat roll target also takes effect at the next eligible fill. The fixture supplies closes only. Fees, slippage, expiry handling, P&L and broker orders are outside this signal pipeline.

`model_metadata.json` records the inclusive split, effective pair configuration, units, seed, package versions, input/config/output SHA-256 hashes, fitted parameters, likelihood history, iteration-limit status, state diagnostics and label decisions. Use separate output directories for concurrent runs and verify the two CSV hashes when exchanging files.

## Code map

| File | Responsibility |
| --- | --- |
| `src/data.py` | Validate quotes, select contracts, align both legs and find overlap prices. |
| `src/spreads.py` | Estimate hedge ratios, construct quoted and linked spreads, calculate z-scores and training diagnostics. |
| `src/ar_model.py` | Fit AR(1) and produce next-close forecasts and changes. |
| `src/hmm_model.py` | Build features, standardize, fit, filter and characterize regimes. |
| `src/signals.py` | Maintain baseline and AR directions and calculate signed HMM-sized targets. |
| `scripts/run_pipeline.py` | Coordinate the fixed split and publish the three exports. |
| `scripts/download_yahoo.py`, `scripts/download_databento.py` | Import free equity histories and optional cost-gated futures data. |
| `src/screening.py` | Summarize frozen training fits and export the pair comparison. |
| `tests/` | Generate synthetic data and check units, rolls, alignment, filtering, positions and training isolation. |
