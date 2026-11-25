# Costed backtest of strategies A–D (Mia)

This folder backtests the pipeline exports in `results/real_2026-11-23/` without changing any pipeline code. It covers the three equity/ETF pairs. The five futures pairs have no signals yet.

本文件夹对 `results/real_2026-11-23/` 的信号做带成本的回测，不修改流水线代码。目前覆盖 3 个股票/ETF 配对；5 个期货配对还没有信号。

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

规则在看结果之前就定好：收盘出信号、次日开盘成交；用原始股价；每对 100 万美元资本，满仓 = 总名义金额 1 倍；成本含佣金、滑点、借券费；验证期 2023–2024，测试期 2025–2026.11；对照组 = A、B 的方向 × 验证期匹配的常数。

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

所有指标（含验证期、全期、成本、换手率、平均每笔盈亏）见 `output/backtest_summary.csv`。

## Findings

1. **AR(1) confirmation does not help.** B earned less than A on KO/PEP and XOM/CVX in the test, and in the full period. It mainly removes trades, including winning ones.
2. **HMM sizing mostly switches the strategy off.** In the test, C and D were invested on about 2% of days, with average exposure below 0.5% for KO/PEP and XOM/CVX. The HMM put most test days in the high-volatility state.
3. **Against exposure-matched controls, the HMM looks better, but the evidence is thin.** C beat its control on KO/PEP and XOM/CVX in both validation and test. But the test result rests on 1–2 trades and under 0.5% of capital. The control constants were matched on validation, and the HMM cut exposure further in the test, so the test exposures differ (0.5% vs 5.9% for KO/PEP).
4. **GLD/IAU loses money in every version.** Gross P&L is about zero and every trade loses after costs. The spread is too small to trade.
5. **The baseline itself is not robust.** A lost money in validation (−4.9% and −5.0%) and made money in the test (+2.7% and +5.2%), with drawdowns up to −11%.

1. **AR(1) 确认没有帮助**：测试期和全期，B 在 KO/PEP、XOM/CVX 上都不如 A，主要是少做了交易，包括赚钱的交易。
2. **HMM 仓位基本上是把策略关掉了**：测试期 C、D 只有约 2% 的天数持仓，KO/PEP、XOM/CVX 的平均仓位不到 0.5%；HMM 把大部分测试日都判为高波动。
3. **和同等仓位的对照组比，HMM 看起来更好，但证据很弱**：C 在 KO/PEP、XOM/CVX 的验证期和测试期都跑赢对照组，但测试期只靠 1–2 笔交易、不到资本的 0.5%；而且对照常数是在验证期匹配的，测试期 HMM 仓位进一步缩小，两者仓位并不相同（KO/PEP 0.5% 对 5.9%）。
4. **GLD/IAU 所有版本都亏**：扣成本前大约为零，每笔都亏，价差太小，不值得交易。
5. **基础策略本身也不稳**：A 在验证期亏（−4.9%、−5.0%），测试期赚（+2.7%、+5.2%），回撤最高 −11%。

**Answer to the main question:** on these three pairs, adding AR(1) does not improve profitability. HMM sizing improves risk-adjusted numbers mainly by cutting exposure. There is a hint of better timing than the matched controls, but too few trades to rely on.

**对核心问题的回答**：在这 3 个配对上，加 AR(1) 不能提高盈利；HMM 主要靠减少仓位改善风险调整后的指标，和对照组相比有一点择时优势的迹象，但交易太少，不能下结论。

## Futures pairs

`prepare_futures.py` builds the signals from the Databento files already in the repo, so no new data is bought. It stitches the three local chunks per root and then calls the repository's own `prepare()` and `run_pipeline()` unchanged, with training ending 2022-12-31. These cleaning steps happen before the data reaches the repository code:

- liquid listed months only (GC GJMQVZ, SI HKNUZ, ZW HKNUZ, ZS FHKNQUX, CL/HO all months);
- UTC weekend bars dropped;
- expiry restatements of the same contract (e.g. GCX1, one hour) set to the latest value, and printed;
- numeric instrument IDs that the exchange recycled for a different contract years later are split into separate contracts (the ID gets a two-digit suffix), and each bar goes to the contract live on that date. Every case is printed.

`run_futures_backtest.py` holds actual contract IDs and fills at the next session's close, because Databento's daily close is only known after the UTC day ends. Capital is $10m per pair. Costs are $2.50 per contract per side plus 1 tick.

`prepare_futures.py` 用仓库里已有的 Databento 数据（不花钱）拼接每个品种的三段数据，再原封不动地调用仓库自己的 `prepare()` 和 `run_pipeline()`，训练截止 2022-12-31。数据进入仓库代码前做了三步清理：只用流动性好的月份合约；去掉 UTC 周末日线；某些合约（如 GCX1）的到期时间被改了一小时，统一用最新值，其他任何身份变化仍会报错。`run_futures_backtest.py` 按真实合约持仓，在下一个交易日收盘成交（因为 Databento 的日收盘要到 UTC 一天结束才知道）；每对 1000 万美元；成本每张每边 2.5 美元加 1 个最小跳动。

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

CL/HO 和 HO/HO2 在 Mia 的 Mac 上运行，因为需要 Git LFS 大文件；同一次运行中 GC/GC2、GC/SI、ZW/ZS 的数字与沙盒结果完全一致。8 个配对的完整结果见 `all_pairs_summary.csv`。

## Overall answer (all eight pairs)

**1. AR(1) confirmation does not add edge.** It lowered Sharpe in all three pairs where the baseline made money in the test: KO/PEP 0.19 → −0.03, XOM/CVX 0.44 → 0.06, ZW/ZS 1.41 → 0.47. It only "helped" where the baseline lost money, by trading less. In validation, B beat A in 4 of 8 pairs. AR filters out winners and losers alike.

**2. HMM sizing mostly reduces exposure.** In the test, exposure was often below 1%. The fair test compares Sharpe ratios with the exposure-matched control, because Sharpe does not depend on position size. On that test, C or D beat its control in **13 of 24** pair/period comparisons, close to a coin flip (`hmm_vs_controls.csv`):

- It beat the control in both periods only on KO/PEP and XOM/CVX, where the test rests on 1–2 trades.
- It avoided one clear loss on GC/SI, the silver shock of Dec 2025 to Jan 2026.
- It was worse than the control on GLD/IAU in both periods and on HO/HO2 in the test.
- On CL/HO it was better in the test but worse in validation.

**3. The baseline works on only one pair.** ZW/ZS is the only pair that made money in both validation (+10.3%) and test (+15.6%). CL/HO lost 30% in the test. Three long-spread trades (long CL, short HO) in January, February–March and July 2026 lost $3.4m between them, more than the whole test loss, as heating oil rose faster than crude. This is the fixed 1:1 hedge risk found in the previous project.

**1. AR(1) 确认没有带来优势**：在测试期基础策略赚钱的 3 个配对里，加 AR 后 Sharpe 都变差了：KO/PEP 0.19 → −0.03，XOM/CVX 0.44 → 0.06，ZW/ZS 1.41 → 0.47。它只在基础策略亏钱的配对里因为少交易而"改善"。验证期 8 个配对中 B 只赢 A 4 个。AR 把赚钱和亏钱的交易一起过滤掉。

**2. HMM 主要是在减仓**：测试期仓位常常低于 1%。公平的比较是和同等仓位的对照组比 Sharpe，因为 Sharpe 不受仓位大小影响。按这个标准，C/D 在 24 次配对×时期比较中赢了 **13 次**，接近抛硬币（见 `hmm_vs_controls.csv`）：

- 只有 KO/PEP、XOM/CVX 在两个时期都赢过对照组，但测试期只靠 1–2 笔交易；
- 在 GC/SI 上明显避开了一次大亏，即 2025 年 12 月到 2026 年 1 月的白银暴涨暴跌；
- GLD/IAU 两个时期都不如对照组，HO/HO2 测试期不如对照组；
- CL/HO 测试期更好、验证期更差。

**3. 基础策略只在一个配对上有效**：只有 ZW/ZS 在验证期（+10.3%）和测试期（+15.6%）都赚钱。CL/HO 测试期亏 30%：2026 年 1 月、2–3 月、7 月三笔做多价差（多原油、空取暖油）合计亏 340 万美元，比整个测试期的亏损还多，当时取暖油涨得比原油快。这就是上个项目发现的固定 1:1 对冲风险。

## Limitations

- CL/HO 2016–2022 needs `git lfs pull` (252 MB definition file). 162 CL bars dated before their contract's first definition were dropped (one far-dated contract, early 2016).
- Fixed capital per pair ($1m equities, $10m futures), no compounding, no margin or financing model.
- Equities fill at the open with 2 bp slippage; futures fill at the next close with 1 tick. No liquidity limit beyond whole shares or contracts.
- Few trades per pair (about 20 in each period), so single trades move the results.

- CL/HO 2016–2022 需要 `git lfs pull`（252 MB 合约定义文件）；删除了 162 根早于合约首次定义的 CL 日线（2016 年初的一个远月合约）。
- 每对固定资本（股票 100 万、期货 1000 万美元），不复利，未建模保证金和融资。
- 股票开盘成交加 2 个基点滑点，期货次日收盘成交加 1 个最小跳动；除整股/整张外没有流动性限制。
- 每对交易次数少（每个时期约 20 笔），单笔交易就能明显影响结果。
