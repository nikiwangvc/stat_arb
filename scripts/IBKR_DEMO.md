# TWS Demo strategy runner

Run from the repository root. The default command verifies the single managed account DUR408573, and evaluates HO/HO2 and ZW/ZS over one TWS connection.

```sh
.venv/ibkr/bin/python scripts/ibkr_demo.py
```

The runner prints NO TRADE for a flat, pending or continuing target. Only an actionable entry or exit triggers execution quote and inventory requests. A pending entry is an armed threshold crossing. A confirmed entry first occurs on its confirmation close. An open model position indicates that the strategy still holds its target on a later close. The broker inventory is reported separately. Missing history produces DATA UNAVAILABLE; delayed or incomplete quotes can block execution while the research state remains visible.

The signal records in `results/ibkr_demo/DUR408573/events.jsonl` include the UTC observation time, completed bar date, earliest signal availability, historical contract identities, resolved conIds, observed quotes and execution-block reasons. Repeated runs on one bar append timestamped observations.

The runner uses the existing annual revised reversal strategy, completed UTC bars and archive overlap checks. A new confirmation can open a position. A continuing signal holds its original lots. A close-time transition to a flat target can close journal-owned positions in the two verified contracts. A changed contract, unmatched position or incomplete history requires review. The runner evaluates once per invocation. A limit order sent at invocation can fill at a different time and price from the historical next-close convention.

For verified Demo account DUR408573, ZW/ZS has a fixed daily dollar-volatility budget of $1,000 for new entry bars after December 3, 2026. HO/HO2 uses 0.1% of its 70% share of reported USD equity. The 70/30 equity allocation still determines each pair's 80% collateral ceiling, subject to available funds and the original strategy lot count. Sizing uses 20 completed daily dollar changes and the existing whole-contract hedge rules.

## Enable a paper strategy cycle

With TWS displaying **SIMULATED TRADING** for DUR408573, run:

```sh
.venv/ibkr/bin/python scripts/ibkr_demo.py --submit-demo --confirm-account DUR408573
```

The command evaluates HO/HO2 first, then ZW/ZS, once per invocation. Add `--pair ZW_ZS` or `--pair HO_HO2` for a single pair. Both flags are required for submission. The account must be the sole account returned by TWS. Setting `simulation_enabled: false` in `config/ibkr_demo.yaml` disables submission.

A confirmed entry or transition to flat can generate one directly routed two-leg IOC limit order. For delayed snapshots the limit uses the reported ask on the bought leg and bid on the sold leg. Both legs must have the same feed type, valid ticks, uncrossed prices and sufficient displayed size. Receipt times must be within 120 seconds and within 60 seconds across the pair. Receipt times measure when this program received delayed data. Execution can occur at different market conditions. Live quotes retain their exchange timestamp checks.

Before sending, the runner requires a clean broker margin and commission preview, refreshes the account and inventory, and verifies the same limit, available funds and collateral. A rejected preview or unsupported combo route blocks that order.

## Weekday 9 PM schedule on macOS

Run these commands from the repository root as the macOS user who runs TWS. Install the calendar and set the shell variables used below.

```sh
job=com.nikiwangvc.stat-arb-demo
domain="gui/$(id -u)"
.venv/ibkr/bin/python scripts/install_ibkr_launchd.py
```

With TWS displaying **SIMULATED TRADING** for **DUR408573**, explicitly enable scheduled Demo submissions and load the calendar once. The installed plist defaults to disabled. The user's launchd enablement persists across logins.

```sh
launchctl enable "$domain/$job"
launchctl bootstrap "$domain" "$HOME/Library/LaunchAgents/$job.plist"
```

Inspect the loaded triggers, enablement, last exit status, and logs.

```sh
launchctl print "$domain/$job"
launchctl print-disabled "$domain" | grep -F "$job"
tail -n 30 "$HOME/Library/Logs/stat_arb/demo.out.log" "$HOME/Library/Logs/stat_arb/demo.err.log"
tail -n 10 results/ibkr_demo/DUR408573/events.jsonl
```

To disable future runs and unload the agent, run the following between cycles. Keep the journal for reconciliation when re-enabling. Use the enable and bootstrap commands above to resume.

```sh
launchctl disable "$domain/$job"
launchctl bootout "$domain/$job"
```

Keep the Mac awake, logged in and set to America/New_York, with TWS serving the sole account DUR408573 on 127.0.0.1:7497. The weekday trigger is 9:00 PM. The `scheduled_window_minutes` setting in `config/ibkr_demo.yaml` defaults to 60, so starts and new order submissions are allowed from 9:00 PM until just before 10:00 PM. The runner logs `STALE RUN` outside that window. It claims the New York date in the locked journal before connecting and reserves each order before sending. A missed day is skipped. Orders already sent continue through the existing monitoring and reconciliation checks.

Both legs must have a completed bar for the scheduled date under the strategy's UTC convention. For a TWS extension, each leg must have a trade in the final 30-minute interval through its exchange close or UTC midnight. The existing archive must overlap the broker's two-week history request. Keep the native archive, expiry roster and fitted annual model current or the runner will log the missing inputs and skip the affected pair.

The scheduled run requests account positions, open orders, USD equity, available funds and account-wide simulated P&L even on a no-trade day. The journal distinguishes missing broker reports from a reported zero. A closed exchange session, including Friday evening, blocks submission. Execution uses the observed combo limit at submission after 9 PM. Fills, partial fills and cancellations reflect TWS responses. Historical results use the model's next-bar close assumption.

## Monitoring and recovery

The account-specific runner writes timestamped JSON lines to `results/ibkr_demo/DUR408573/events.jsonl` and holds an exclusive local lock. Keep that journal across runs. The signal reference prevents duplicate attempts on the same pair, action and bar. Execution IDs link fill reports to commissions and realized P&L. Account P&L callbacks have account-wide scope.

An IOC limits the lifetime of any unfilled balance at the broker. A reported partial fill also triggers cancellation of the remaining combo. After a terminal status, the runner checks signed leg executions, costs, open orders and refreshed positions. It never submits a replacement leg. If the connection drops after reservation or the records disagree, further submissions are blocked. Inspect TWS trades, open orders and positions against the journal before manual recovery. Reconnecting in preview mode collects broker records without retrying the order. A position in an outgoing contract that has rolled out of discovery requires manual management.

## Verification

```sh
.venv/bin/python -m pytest -q
.venv/ibkr/bin/python -m unittest tests.test_ibkr_demo_orders
```

The second command runs the official client’s order objects against mock callbacks and a mocked order transport.
