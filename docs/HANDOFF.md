# Handoff notes (3 Dec 2026)

Branch: `fix/backtest-lookahead` (not merged into `master`). Read this before changing anything.

## Working rules

- Do not store data, clones, downloads or scratch output on `C:`. Use `D:\claude-work` for scratch.
- The live bots run from this folder (`live_scanner.py`, `run_challenge_fleet.py`, `api_server.py`,
  `challenge_trader.py --model cisd` / `liquidity_transfer`). Do not switch branches or restart them without asking.
- **Do not run `tests/test_phase1_fixes.py`** as it is: it moves the real `exports/challenge_trades.csv`
  into `archive/`. Read any test before running it.
- Keep the stop beyond the 4H SFP wick. Tighter stops were rejected.

## What changed on this branch

- **Lookahead fixed:** a higher-timeframe candle is used only after it has closed.
- **Trading costs added:** `FEE_RATE = 0.001`, `SLIPPAGE_RATE = 0.0003` in `core/config.py`.
- **4H SFP stop:** `SL_MODE = "4h_sfp"` in `core/config.py`. No 4H SFP means no trade. `"legacy"` restores the old logic.
  Only the backtest (`models/backtest_cisd.py`) uses this; the live stop logic in `challenge_trader.py` is unchanged.
- **Time exit fixed:** `TIME_INVALID` used to book -1R whatever the price was. It now books the R at the close.
- The branch also carries earlier uncommitted work on the live scripts and `start_all.bat`.
- Tests: `python -m unittest tests.test_costs tests.test_lookahead` (5 tests passed, about 5 minutes).

## Test results so far

None of the variants below is profitable after costs.

CISD backtest, BTC/ETH/SOL, April 2025 to April 2026, after the time-exit fix (USD):

| Stop variant | Trades | Gross | After futures fees |
| --- | --- | --- | --- |
| Old stop | 223 | -838 | -3225 |
| 4H SFP (current default, 3.5% cap, 8h limit) | 156 | -1252 | -2524 |
| 4H SFP, no width cap | 219 | -853 | -2189 |
| 4H SFP, no cap, no time limit | 70 | +50 | -335 |

- Old stop with spot fees: -5574.
- About 28% of the 4H SFP stops used an SFP that price had already broken (those trades did better).
- Fee, stop-width and volatility-filter figures produced before the time-exit fix are not valid.
- Daily bias: 7 rules (including the 1H bias) on 15 coins, 2021-2026, were all close to a coin flip.
  The size of a day's range was somewhat predictable; its direction was not.
- The CISD code has no concept of a range, so these results do not test the range strategy below.

## The range strategy (defined by the owner, not yet backtested)

1. Mark 4H ranges from the left. A range is a swing plus the immediate opposite swing (L-H-L or H-L-H),
   using 3-candle swings. Its size does not matter.
2. Everything inside the range is internal structure and is ignored.
3. Only a candle **close** beyond an edge breaks the range. A wick beyond that closes back inside is an SFP and the range holds.
4. Follow the current, latest range. Older swings are liquidity.
5. Trade only the extremes: short the upper part (premium), long the lower part (discount), after a 4H sweep of that edge.
6. Entry: 15m SFP plus structure shift, then entry on the retest.
7. Stop: beyond the 4H SFP wick.
8. Target: the opposite external swing of the range if no FVG is in between. If the FVG already gives 2R, target it; otherwise wait.
9. Filters: do not fight a daily or weekly sweep, check that BTC agrees, trade few instruments (BTC, ETH, SOL, HYPE, gold, maybe one alt).

### Range marker

Current code: `research/claude-session/ranges/ranges2.py`, function `mark2`. `ranges.py` holds `load()` and the
old, superseded `mark()`. Run from inside the `ranges` folder: `python plot2.py` (data: `btc4h.json`,
1500 Binance USDT-M BTC 4H candles, 25 March to 30 November 2026).

- Break up at candle b: new low = latest swing low before b; new high = first swing high at or after b. Break down is the mirror.
- `seed=(high candle, low candle, first active candle)` starts from a hand-drawn range. Seeded from the first
  early-August range, the next four ranges matched the owner's drawing.
- 0.05% break tolerance. It was **tuned on the owner's examples**, so it is not independently validated.
- 83 ranges since 25 March, median life 1.2 days.
- Charts `final_*.png` are waiting for the owner to mark which ranges are right or wrong (reply in text).

## Next steps (proposed, not yet approved)

1. Owner checks the nine range charts.
2. Add the sweep, 15m entry and 4H SFP stop on top of `mark2`, then backtest with costs and an out-of-sample period.

## Other open issues

- The stats report leaves BE and `TIME_INVALID` trades out of the profit factor.
- The API has no authentication.
- The Telegram rulebook path is broken.
- Config values and the docs disagree in places.

## Research scripts

`research/claude-session/` holds one-off scripts (`ranges/`, `cisd/`, `sl4h/`, `bias/`). They have hard-coded
`E:/backtest` and `D:/claude-work/...` paths, and their CSV and pickle outputs are not in git.
`bias/stage1.py` needs a separate repository that provides `models.ggshot_v2`.
