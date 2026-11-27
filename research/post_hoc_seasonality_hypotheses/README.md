# Seasonal profitability hypotheses for HO/HO2 and ZW/ZS

**Status: saved for later.** This is a brief for exploratory post-hoc analysis of the existing revised reversal-confirmed strategy at its original unsized exposure.

## Question and predefined groups

Does risk-normalized, after-cost profit per completed trade differ by entry season?

| Pair | Entry-date groups |
|---|---|
| HO/HO2 | April–September and October–March |
| ZW/ZS | Soybean planting in April–June, harvest in September–November, and all remaining months |

Use each trade’s actual entry date. Attribute its complete net P&L to that entry group, including when the trade exits in another season. Use daily marked P&L only to describe when gains and losses accrued.

## Analysis for the later run

- Define and document a dollar-risk denominator using information available at entry. Apply the same definition across seasons and report how many trades have usable risk estimates.
- Report group sizes, risk-normalized effects and bootstrap confidence intervals. Document the resampling unit and how few independent years are available. Include p-values where the sample supports meaningful inference.
- Use a parsimonious regression with relevant controls for trade direction, entry volatility, fitted hedge ratio and contract characteristics. Check whether the available observations support each adjustment. For HO, consider curve shape and time to expiry. For grain, examine the unusual same-side wheat exposure in 2021.
- Show each year’s contrasts and analyze annual-refit and frozen results separately. Identify shared dates and trades when comparing schedules.
- Produce concise presentation-ready figures and a plain-English assessment of whether the data support a seasonal difference. Explain uncertainty from small groups, overlapping evaluations and prior inspection. Keep the strategy and seasonal definitions fixed throughout.

## Starting materials

Local research inputs, with paths relative to the repository root:

- Completed descriptive seasonality report — `research/post_hoc_seasonality/README.md`
- Trade entries and decision-time conditions — `research/post_hoc_market_conditions/entries.csv`
- Hedge ratios, signed lots and leg P&L — `research/two_pair_audit/trade_attribution.csv`
- Audited daily P&L — `research/two_pair_audit/audited_daily.csv`
